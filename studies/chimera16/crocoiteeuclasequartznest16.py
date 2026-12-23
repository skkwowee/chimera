"""Opal split likelihood with series-disjoint inner predictions per outer training fold."""

import numpy as np
from crocoiteeuclasegarnetdata16 import SIDE
from crocoiteeuclasejaspernet16 import exposure, gpu
from crocoiteeuclasekyaniteshot16 import OUT, SEEDS, SPLITS, torch
from crocoiteeuclasenacrechain16 import graph

FILE = OUT / "crocoiteeuclasequartznest-local.npz"
from crocoiteeuclasemicanet16 import data
from crocoiteeuclaseopalscore16 import load
from crocoiteeuclasepearlcue16 import FILE as CUE


def fit(b, split, mode, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tr, te = b[split + "_tr"], b[split + "_te"]
    n = len(tr)
    x = gpu(b["x"])
    length, y = map(gpu, exposure(b, 4, "clock"))
    live = gpu(b["mask"])
    margin = gpu((b["y"].any(2) @ SIDE).astype("f"))

    def new(k, h, factor=0.0):
        return torch.nn.Parameter(torch.randn(n, k, h, device="cuda") * factor)

    params = [new(x.shape[-1], 4), new(x.shape[-1], 12, x.shape[-1] ** -0.5), new(12, 4, 0.05)]
    params.extend([new(x.shape[-1], 1), new(12, 1, 0.05)])
    f, g, _, tie, normal, reply, again = [gpu(v.astype("f")) for v in graph(b)]
    allowed = normal + reply + again
    avg = [torch.zeros_like(w) for w in params]
    opt = torch.optim.AdamW(params, lr=0.022, weight_decay=0.15, fused=True)
    draws = gpu(np.stack([rng.choice(np.flatnonzero(t), (300, 32)) for t in tr]))

    def run(idx, w):
        a = x[idx].flatten(1, 3)
        z = a @ w[0]
        hidden = torch.nn.functional.silu(a @ w[1])
        z = z + hidden @ w[2]
        logits = z.reshape(*idx.shape, 10, 5, 4) - 3 - np.log(4)
        rate = (logits - torch.nn.functional.softplus(logits - 1)).masked_fill(~live[idx].unsqueeze(4), -50)
        death = 1 - (-rate.exp().sum((3, 4))).exp()
        side = death.reshape(*idx.shape, 2, 5).sum(-1)
        order = rate.logsumexp(-1).flatten(2)
        if mode == "split":
            order = (a @ w[3] + hidden @ w[4]).reshape(*idx.shape, 50).clamp(-20, 12) - 3
            order = order.masked_fill(~live[idx].flatten(2), -50)
        return rate, side[..., 1] - side[..., 0], order

    for step, idx in enumerate(draws.unbind(1)):
        rate, s, order = run(idx, params)
        m = margin[idx]
        hazard = (rate.exp() * length[idx] - rate * y[idx]).sum()
        first = order.exp().sum(-1).log1p() - (f[idx] * order).sum(-1)
        second = (f[idx] * (order.exp() @ allowed.T).log1p()).sum(-1) - (g[idx] * order).sum(-1)
        seq = (first if mode != "second" else 0) + (second if mode != "first" else 0)
        weight = {"base": 0.0, "weak": 0.1, "strong": 1.0}.get(mode, 0.4)
        loss = (((s - m) ** 2).sum() + hazard + weight * ((1 - tie[idx]) * seq).sum()) / 32
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step >= 150:
            for a, w in zip(avg, params, strict=True):
                a += w.detach() / 150
    rows, cols = np.where(te)
    out = np.full((len(cols), 10, 5, 4), np.nan, dtype="f")
    seq = np.full((len(cols), 50), np.nan, dtype="f")
    idx = np.stack([np.resize(np.flatnonzero(k), te.sum(1).max()) for k in te])
    lookup = np.cumsum(te, axis=1) - 1
    with torch.no_grad():
        for start in range(0, idx.shape[1], 64):
            part = idx[:, start : start + 64]
            v, _, w = run(gpu(part), avg)
            v = v.exp().cpu().numpy()
            w = w.exp().cpu().numpy()
            pos = lookup[rows, cols] - start
            keep = (pos >= 0) & (pos < part.shape[1])
            out[keep] = v[rows[keep], pos[keep]]
            seq[keep] = w[rows[keep], pos[keep]]
    seq[~b["mask"][cols].reshape(len(cols), 50)] = 0
    assert np.isfinite(seq).all()
    out[~b["mask"][cols]] = 0
    assert np.isfinite(out).all()
    return out, seq


def main():
    torch.use_deterministic_algorithms(True)
    b = data()
    with np.load(CUE) as a:
        b["x"] = np.concatenate([b["x"], a["step"]], -1)
    _, z, d, _ = load()
    series = d.series.to_numpy()[z["r"][b["s"]]]
    _, inv = np.unique(series, return_inverse=True)
    group = np.random.default_rng(3811).permutation(inv.max() + 1)[inv] % 3
    out = {"group": group}
    for split in SPLITS:
        train = b[split + "_tr"]
        assert not (train & b[split + "_te"]).any()
        for h in range(3):
            tr = train & (group != h)
            te = train & (group == h)
            assert tr.any(1).all() and te.any(1).all()
            inner = dict(b, inner_tr=tr, inner_te=te)
            v, s = fit(inner, "inner", "split", SEEDS[0])
            v2, s2 = fit(inner, "inner", "split", SEEDS[1])
            key = split + str(h)
            out[key] = (v + v2) * 0.5
            out[key + "_seq"] = (s + s2) * 0.5
            del v, s, v2, s2
            print(key, len(out[key]), flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
