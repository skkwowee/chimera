"""Learn scores over remaining directed gun duels. First-pair and
follow-up labels select training losses only, never held-out features."""

import numpy as np
from crocoiteberylbranch16 import tensor
from crocoiteberylnet16 import ROOT, build, context, development, edges, g, sample, targets, torch, update
from torch.nn import functional as F

FILE = ROOT / "crocoitezirconnet-second-local.npz"


def relations():
    p, w = edges()
    legal = (w[:, None] != p) & (w[:, None] != w)
    # Return, other answer, repeat, other same-side kill.
    kind = np.select([p[:, None] == w, p[:, None] // 5 != p // 5, p[:, None] == p], [0, 1, 2], default=3)
    return legal, kind


def labels(z, b):
    s = b["s"]
    key = z["r"].astype(np.int64) * 10**7 + z["t"]
    order = np.argsort(key)
    pos = np.searchsorted(key[order], key[s], "right") + 1
    use = b["branch"] > 0
    j = order[pos[use]]
    second = np.full(len(s), 50, dtype=int)
    second[use] = z["p"][j] * 5 + z["w"][j] % 5
    np.testing.assert_array_equal(key[j] - key[s[use]], b["nxt"][use] + 32)
    p, w = edges()
    np.testing.assert_array_equal(w[second[use]], z["w"][j])
    legal, kind = relations()
    pair = b["firstedge"][use], second[use]
    assert legal[pair].all() and b["valid"][np.where(use)[0], second[use]].all()
    np.testing.assert_array_equal(kind[pair], np.array([-1, 0, 0, 1, 2, 3])[b["branch"][use]])
    return second


def train(x, b, tr, te, mode):
    torch.manual_seed(301)
    rng = np.random.default_rng(301)
    n = len(tr)

    def layer(i, j):
        return torch.nn.Parameter(torch.randn(n, i, j, device="cuda") / i**0.5)

    params = [layer(x.shape[2] + 1, 20), layer(20, 6), layer(x.shape[2] + 1, 6)]
    opt = torch.optim.AdamW(params, lr=0.01, weight_decay=1.2, fused=True)
    avg = [torch.zeros_like(v) for v in params]
    observed = b["firstedge"] < 50
    draws = tensor(np.stack([rng.choice(np.flatnonzero(h & observed), (240, 48)) for h in tr]))
    # Moments only from training boards and valid edges.
    weight = tr.astype(float) / (tr @ b["valid"].sum(1))[:, None]
    mu = weight @ (x * b["valid"][:, :, None]).sum(1)
    sd = np.sqrt((weight @ ((x * x) * b["valid"][:, :, None]).sum(1) - mu**2).clip(0.0025))
    mu, sd = [tensor(v.astype("f"))[:, None] for v in (mu, sd)]
    data = tensor(x)
    valid = tensor(b["valid"])
    legal, kind = map(tensor, relations())
    first = tensor(b["firstedge"].astype(np.int64))
    second = tensor(b["nextedge"].astype(np.int64))

    def run(ix, weights, training):
        a, h, c = weights
        z = ((data[ix].flatten(1, 2) - mu) / sd).clamp(-4, 4)
        z = torch.cat([z, torch.ones_like(z[:, :, :1])], 2)
        return (F.dropout(F.silu(z @ a), 0.3, training) @ h + z @ c).reshape(n, -1, 50, 6)

    for k, ix in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        out = run(ix, params, True).flatten(0, 1)
        e = first[ix].flatten()
        score = out[:, :, :4].gather(2, kind[e].unsqueeze(2)).squeeze(2)
        allowed = legal[e] & valid[ix].flatten(0, 1)
        quiet = out[torch.arange(len(e), device="cuda"), e, 4] + 3.2
        logits = torch.cat([score.masked_fill(~allowed, -100), quiet[:, None]], 1)
        loss = F.cross_entropy(logits, second[ix].flatten(), reduction="sum")
        aux = F.cross_entropy(out[:, :, 5].masked_fill(~valid[ix].flatten(0, 1), -100), e, reduction="sum")
        ((loss + 0.4 * aux * (mode != "single")) / 48).backward()
        opt.step()
        if k >= 120:
            with torch.no_grad():
                for u, v in zip(avg, params, strict=True):
                    u.add_(v / 120)
    result = np.zeros((len(x), 50, 5), "f")
    with torch.no_grad():
        for lo in range(0, te.sum(1).max(), 64):
            idx = np.stack([np.resize(np.flatnonzero(h)[lo : lo + 64], 64) for h in te])
            pred = run(tensor(idx), avg, False).cpu().numpy()
            for h, v in zip(te, pred, strict=True):
                take = np.flatnonzero(h)[lo : lo + 64]
                result[take] = v[: len(take), :, :5]
    result[:, :, 4] += 3.2
    return result


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    b, make = update(z, targets(z), 32)
    s = b["s"]
    b["nextedge"] = labels(z, b)
    direct, support = build(z, b, make)
    board = np.broadcast_to(context(z, b)[:, None, :], (*direct.shape[:2], 6))
    line = support("project")
    base = make("full")
    print(np.bincount(b["branch"]), len(s), flush=True)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("full", "single", "static", "mute", "silent"):
            if split != "strict" and mode in ("single", "silent"):
                continue
            x = direct.copy()
            if mode == "static":
                x[:, :, base.shape[2] + 8 :] = 0
            if mode == "silent":
                x[:, :, 36:44] = 0
            extra = line if mode not in ("static", "mute") else line * 0
            feat = np.concatenate([x, board, extra], 2).astype("f")
            b[split + "_" + mode] = train(feat, b, tr[:, s], te[:, s], mode)
            print(split, mode, flush=True)
    np.savez(FILE, **b)


if __name__ == "__main__":
    main()
