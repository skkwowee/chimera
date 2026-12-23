"""Nested series-held-out calibration scores for every outer training landmark."""

import numpy as np
from crocoiteeuclasegarnetdata16 import SIDE
from crocoiteeuclasejaspernet16 import exposure, gpu
from crocoiteeuclasekyaniteshot16 import OUT, SEEDS, SPLITS, torch
from crocoiteeuclasenacrechain16 import graph

FILE = OUT / "crocoiteeuclasespinelnest-local.npz"
from crocoiteeuclasemicanet16 import data
from crocoiteeuclaseopalscore16 import load
from crocoiteeuclaserubypeak16 import FILE as CUE
from crocoiteeuclasespinelangle16 import FILE as ANGLE


def fit(b, split, mode, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tr, te = b[split + "_tr"], b[split + "_te"]
    n = len(tr)
    x = gpu(b["x"])
    length, y = map(gpu, exposure(b, 4, "clock"))
    live = gpu(b["mask"])
    eligible = gpu(b["eligible"])
    margin = gpu((b["y"].any(2) @ SIDE).astype("f"))

    def new(k, h, factor=0.0):
        return torch.nn.Parameter(torch.randn(n, k, h, device="cuda") * factor)

    params = [new(x.shape[-1], 4), new(x.shape[-1], 12, x.shape[-1] ** -0.5), new(12, 4, 0.05)]
    params.extend([new(x.shape[-1], 1), new(12, 1, 0.05)])
    params.extend([new(x.shape[-1], 1), new(12, 1, 0.05)])
    aux = gpu(b[mode].astype("f"))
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
        order = (a @ w[3] + hidden @ w[4]).reshape(*idx.shape, 50).clamp(-20, 12) - 3
        order = order.masked_fill(~live[idx].flatten(2), -50)
        extra = (a @ w[5] + hidden @ w[6]).reshape(*idx.shape, 10, 5) - 4
        return rate, side[..., 1] - side[..., 0], order, extra.masked_fill(~eligible[idx], -50)

    for step, idx in enumerate(draws.unbind(1)):
        rate, s, order, extra = run(idx, params)
        m = margin[idx]
        hazard = (rate.exp() * length[idx] - rate * y[idx]).sum()
        first = order.exp().sum(-1).log1p() - (f[idx] * order).sum(-1)
        second = (f[idx] * (order.exp() @ allowed.T).log1p()).sum(-1) - (g[idx] * order).sum(-1)
        seq = first + second
        weight = 0.4
        binary = torch.nn.functional.binary_cross_entropy_with_logits(extra, aux[idx], reduction="sum")
        loss = (((s - m) ** 2).sum() + hazard + 0.5 * binary + weight * ((1 - tie[idx]) * seq).sum()) / 32
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step >= 150:
            for a, w in zip(avg, params, strict=True):
                a += w.detach() / 150
    rows, cols = np.where(te)
    out = np.full((len(cols), 10, 5), np.nan, dtype="f")
    ids = np.stack([np.resize(np.flatnonzero(k), te.sum(1).max()) for k in te])
    rank = te.cumsum(1)[rows, cols] - 1
    with torch.no_grad():
        for start in range(0, ids.shape[1], 64):
            part = ids[:, start : start + 64]
            pred = run(gpu(part), avg)[-1].sigmoid().cpu().numpy()
            use = (rank >= start) & (rank < start + part.shape[1])
            out[use] = pred[rows[use], rank[use] - start]
    out[~b["eligible"][cols]] = 0
    assert np.isfinite(out).all()
    return out


def main():
    torch.use_deterministic_algorithms(True)
    b = data()
    with np.load(CUE) as c, np.load(ANGLE) as a:
        b["x"] = np.concatenate([b["x"], c["peak"]], -1)
        b.update(dict(a))
    _, z, d, _ = load()
    series = d.series.to_numpy()[z["r"][b["s"]]]
    _, inv = np.unique(series, return_inverse=True)
    group = np.random.default_rng(3811).permutation(inv.max() + 1)[inv] % 3
    out = dict(group=group)
    for split in SPLITS:
        train = b[split + "_tr"]
        assert not (train & b[split + "_te"]).any()
        result = np.zeros((*train.shape, 10, 5), "f")
        for h in range(3):
            tr = train & (group != h)
            te = train & (group == h)
            assert tr.any(1).all() and te.any(1).all() and not (tr & te).any()
            assert not np.intersect1d(series[group == h], series[group != h]).size
            inner = dict(b, inner_tr=tr, inner_te=te)
            result[te] = np.mean([fit(inner, "inner", "delayed", seed) for seed in SEEDS], axis=0)
            print(split, h, te.sum(), flush=True)
        assert not result[~train].any()
        out[split] = result[train]
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
