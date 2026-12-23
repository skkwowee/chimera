"""Carminite. Injury with survival and injury before death.
Per live player at development misses. Forecast incoming gun damage
within a second and survival through two seconds or round end. Compare
direct joint and conditional forecasts from the same fitted network.
The survival marginal is a separate cross-fitted roster prediction.
"""

import time

import numpy as np
from adamitenet16 import rotate
from pyromorphitenet16 import SETS
from wulfenitenet16 import ROOT, F, Net, development, g, prepare, tensor, torch

FILE = ROOT / "carminitenet-wounds-local.npz"
STEPS = 440
BATCH = 64


def truth(z):
    dead = (z["die"] <= 128) & z["live"]
    hurt = z["labels"][:, :, 1].astype(bool)
    return np.stack([hurt, hurt & ~dead, hurt & dead, dead, z["labels"][:, :, 0]], 2).astype("f")


def risk(f, split, z):
    p = (f[split][:, :64].reshape(-1, 2, 32) @ SETS).reshape(-1, 10)
    assert p[~z["live"]].max() < 1e-5
    return p.clip(0, 1)


def design(inputs, z):
    a = inputs["stride"].cpu().numpy().reshape(-1, 5, 5, 58)
    b = a.transpose(0, 2, 1, 3)
    other = np.concatenate(
        [
            b[:, :, :, 14:28],
            b[:, :, :, :14],
            b[:, :, :, 35:42],
            b[:, :, :, 28:35],
            b[:, :, :, 42:54],
            b[:, :, :, 56:58],
            b[:, :, :, 54:56],
        ],
        3,
    )
    v = np.concatenate([a, other], 1)
    threat = v[:, :, :, 41] * (1 - v[:, :, :, 19]) * (0.05 + v[:, :, :, 36] + v[:, :, :, 37]) + 0.1 * v[:, :, :, 38] * (
        v[:, :, :, 38] >= np.exp(-2)
    )
    peak = np.take_along_axis(v, threat.argmax(2)[:, :, None, None], 2)[:, :, 0] * (threat.max(2) > 0)[:, :, None]
    x = np.concatenate(
        [
            v.max(2)[:, :, :14],
            peak[:, :, 14:42],
            peak[:, :, 54:],
            v[:, :, :, 28:42].max(2),
            threat.sum(2, keepdims=True),
        ],
        2,
    )
    peer = rotate(z["live"])

    def make(name):
        q = x.copy()
        if name == "self":
            q[:, :, 14:] = 0
        if name == "wrong":
            q[:, :, 14:] = x[np.arange(len(x))[:, None], peer, 14:]
        if name == "still":
            q[:, :, 42:46] = 0
        if name == "quiet":
            q[:, :, [9, 10, 11, 12, 13, 23, 24, 25, 26, 27]] = 0
        return tensor(q.astype("f"))

    return make


def fit(x, y, live, tr, te, seed):
    torch.manual_seed(seed)
    net = Net(len(tr), x.shape[-1])
    opt = torch.optim.AdamW(net.parameters(), lr=0.007, weight_decay=0.25, fused=True)
    avg = [torch.zeros_like(v) for v in net.parameters()]
    rng = np.random.default_rng(seed)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(h), (STEPS, BATCH)) for h in tr]))
    for step, ix in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        v = net(x[ix].flatten(1, 2)).reshape(len(tr), BATCH, 10, 5)
        a = y[ix]
        target = a[..., [0, 1, 2, 0, 0]]
        weight = torch.ones_like(target) * live[ix][..., None]
        weight[..., 3] *= 1 - a[..., 3]
        weight[..., 4] *= a[..., 3]
        loss = F.binary_cross_entropy_with_logits(v, target, weight=weight, reduction="sum")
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
        length = te.sum(1).max()
        ix = tensor(np.stack([np.resize(np.flatnonzero(h), length) for h in te]))
        valid = tensor(np.arange(length)[None] < te.sum(1)[:, None])
        rows = []
        for j in ix.split(512, 1):
            rows.append(net(x[j].flatten(1, 2)).sigmoid().reshape(len(tr), -1, 10, 5))
        return torch.cat(rows, 1)[valid][tensor(np.argsort(np.where(te)[1]))].cpu().numpy()


def main():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    inputs, z = prepare()
    make = design(inputs, z)
    live = tensor(z["live"].astype("f"))
    y = tensor(truth(z))
    save = {k: z[k] for k in ("r", "t", "u")}
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for name in ("self", "full", "still", "quiet", "wrong"):
            if split != "strict" and name == "still":
                continue
            x = make(name)
            p = np.mean([fit(x, y, live, tr, te, s) for s in (131, 132)], 0)
            assert np.isfinite(p).all()
            save[split + "_" + name] = p
            print(split, name, round(time.monotonic() - start, 2), p[z["live"]].mean(0), flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
