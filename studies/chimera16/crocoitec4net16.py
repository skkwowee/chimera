"""Residual objective learning. Train conditional on actual two-second
margin and plant outcomes. Average all branches at test using forecast
casualties and plant odds. Inventory observed at initial injury only.
"""

import time

import numpy as np
from crocoiteaidscore16 import data, g, m, truth
from crocoitebuynet16 import FILE as ROSTER
from crocoitebuysite16 import BATCH, ROOT, F, Net, features, target, tensor, torch
from crocoitec4carry16 import features as context
from crocoitec4carry16 import inventory

FILE = ROOT / "crocoitec4net-branch-local.npz"
STEPS = 180


def prior(x, y, plant, delta, tr):
    raw = []
    for h in tr:
        train, st = m.transform(x, h)
        a = np.c_[train, 4 * delta[h]]
        joint = m.logistic(np.c_[a, plant[h] * 3], y[h], penalty=120)
        co = np.stack(
            [m.logistic(a, y[h], penalty=120), m.logistic(a, plant[h], penalty=120), joint[:-1], joint[:-1]], 1
        )
        base = st(x) @ co[:-1]
        base[:, 3] += 3 * joint[-1]
        raw.append(base[:, None, :] + np.arange(-5, 6)[None, :, None] * 4 * co[-1])
    return tensor(np.array(raw, dtype="f"))


def integrate(p):
    a, b, left, right = p.sigmoid().unbind(-1)
    return torch.stack([a, b, left * (1 - b) + right * b], -1)


def fit(x, c, y, delta, tr, te, seed, mode, offset, margin):
    torch.manual_seed(seed)
    net = Net(len(tr), x.shape[-1], c.shape[-1])
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.5, fused=True)
    avg = [torch.zeros_like(v) for v in net.parameters()]
    rng = np.random.default_rng(seed)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(h), (STEPS, BATCH)) for h in tr]))
    fold = torch.arange(len(tr), device="cuda")[:, None]
    for step, ix in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        p = net(x[ix], c[ix]) + offset[fold, ix, margin[ix] + 5]

        def lossfn(pred, label):
            return F.binary_cross_entropy_with_logits(pred, label, reduction="sum")

        loss = lossfn(p[:, :, 0], y[ix])
        if mode != "direct":
            h = delta[ix]
            cond = torch.where(h.bool(), p[:, :, 3], p[:, :, 2])
            loss = loss + 0.45 * lossfn(p[:, :, 1], h) + 0.45 * lossfn(cond, y[ix])
        (loss / BATCH).backward()
        opt.step()
        if step >= STEPS // 2:
            with torch.no_grad():
                for a, b in zip(avg, net.parameters(), strict=True):
                    a.add_(b)
    net.eval()
    with torch.no_grad():
        for a, b in zip(avg, net.parameters(), strict=True):
            b.copy_(a / (STEPS // 2))
        result = np.zeros((len(y), 11, 3))
        for block in range(0, te.sum(1).max(), 256):
            indexes = [np.flatnonzero(h)[block : block + 256] for h in te]
            ids = tensor(np.stack([np.resize(j, 256) for j in indexes]))
            out = integrate(offset[fold, ids] + net(x[ids], c[ids])[:, :, None]).cpu().numpy()
            for j, v in enumerate(indexes):
                result[v] = out[j, : len(v)]
        return result


def main():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    d, z, bank = data(ROSTER)
    make = features(d, z)
    y = d.win.to_numpy()[z["r"]].astype(float)
    delta = truth(z)[1].astype(np.int64)
    lag = target(z)
    core = context(d, z)[0]["full"]
    c = tensor(np.ones((len(y), 1), "f"))
    carry = inventory(z)[1][:, :, 0] & z["live"][:, :5]
    bit = tensor(np.pad(carry, ((0, 0), (0, 5))).astype("f"))[:, None, :, None].expand(-1, 2, -1, -1)
    save = {name: z[name] for name in ("r", "t", "i", "j")}
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        prob = bank[split + "_combined"][:, 10:21, None]
        assert (te.sum(0) == 1).all()
        for sec in (12, 6, 24):
            h = (lag <= 64 * sec).astype(float)
            offset = prior(core, y, h, delta, tr)
            base = np.zeros((len(y), 11, 3))
            for i, u in enumerate(te):
                base[u] = integrate(offset[i]).cpu().numpy()[u]
            save[f"{split}_linear{sec}"] = (prob * base).sum(1)
            for mode in ("route", "wrong", "direct", "quiet", "still", "noaim", "none"):
                if sec != 12 and mode != "route":
                    continue
                if split != "strict" and mode not in ("route", "direct", "wrong"):
                    continue
                x = torch.cat([make(mode), bit], 3)
                if mode == "quiet":
                    x[:, :, :, [13, 14, 19, 20]] = 0
                if mode == "still":
                    x[:, :, :, [12, 23]] = 0
                if mode == "noaim":
                    x[:, :, :, 8:12] = 0
                p = np.mean(
                    [
                        fit(x, c, tensor(y.astype("f")), tensor(h.astype("f")), tr, te, s, mode, offset, tensor(delta))
                        for s in (275, 276, 277)
                    ],
                    0,
                )
                v = (prob * p).sum(1)
                save[f"{split}_{mode}{sec}"] = v[:, :1] if mode == "direct" else v
                print(split, sec, mode, round(time.monotonic() - start, 2), flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
