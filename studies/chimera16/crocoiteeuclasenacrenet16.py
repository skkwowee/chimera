"""Cross-fit death rates inside every outer training set, holding entire
series out of inner training. Keep a compact marked-event table per fold."""

import numpy as np
from crocoiteeuclaseindigoscore16 import load
from crocoiteeuclasemicanet16 import OUT, SEEDS, SPLITS, data, torch
from crocoiteeuclasemicatrade16 import solve

FILE = OUT / "crocoiteeuclasenacrenet-local.npz"
from crocoiteeuclasegarnetdata16 import SIDE
from crocoiteeuclasejaspernet16 import exposure, gpu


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
    avg = [torch.zeros_like(w) for w in params]
    opt = torch.optim.AdamW(params, lr=0.022, weight_decay=0.15, fused=True)
    draws = gpu(np.stack([rng.choice(np.flatnonzero(t), (300, 32)) for t in tr]))

    def run(idx, w):
        a = x[idx].flatten(1, 3)
        z = a @ w[0]
        z = z + torch.nn.functional.silu(a @ w[1]) @ w[2]
        logits = z.reshape(*idx.shape, 10, 5, 4) - 3 - np.log(4)
        rate = (logits - torch.nn.functional.softplus(logits - 1)).masked_fill(~live[idx].unsqueeze(4), -50)
        death = 1 - (-rate.exp().sum((3, 4))).exp()
        side = death.reshape(*idx.shape, 2, 5).sum(-1)
        if mode == "total":
            return rate, side.sum(-1)
        return rate, side[..., 1] - side[..., 0]

    for step, idx in enumerate(draws.unbind(1)):
        rate, s = run(idx, params)
        m = margin[idx]
        hazard = (rate.exp() * length[idx] - rate * y[idx]).sum()
        if mode == "individual":
            probability = 1 - (-rate.exp().sum((3, 4))).exp()
            direction = ((probability - y[idx].sum((3, 4))) ** 2).sum()
        elif mode == "total":
            direction = ((s - y[idx].sum((2, 3, 4))) ** 2).sum()
        elif mode == "reversed":
            direction = ((s + m) ** 2).sum()
        else:
            direction = ((s - m) ** 2).sum()
        weight = {"small": 0.1, "mid": 0.35, "two": 2.0, "four": 4.0}.get(mode, 1.0)
        loss = (weight * direction + hazard) / 32
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step >= 150:
            for a, w in zip(avg, params, strict=True):
                a += w.detach() / 150
    rows, cols = np.where(te)
    out = np.empty((len(cols), 10, 5, 4), dtype="f")
    idx = np.stack([np.resize(np.flatnonzero(k), te.sum(1).max()) for k in te])
    lookup = np.cumsum(te, axis=1) - 1
    with torch.no_grad():
        for start in range(0, idx.shape[1], 64):
            part = idx[:, start : start + 64]
            v = run(gpu(part), avg)[0].exp().cpu().numpy()
            pos = lookup[rows, cols] - start
            keep = (pos >= 0) & (pos < part.shape[1])
            out[keep] = v[rows[keep], pos[keep]]
    out[~b["mask"][cols]] = 0
    assert np.isfinite(out).all()
    return out


def main():
    torch.use_deterministic_algorithms(True)
    b = data()
    _, z, d, _ = load()
    series = d.series.to_numpy()[z["r"][b["s"]]]
    _, inv = np.unique(series, return_inverse=True)
    group = np.random.default_rng(3811).permutation(inv.max() + 1)[inv] % 3
    out = {"group": group}
    for split in SPLITS:
        train = b[split + "_tr"]
        result = np.zeros((*train.shape, 4, 4), "f")
        for h in range(3):
            tr = train & (group != h)
            te = train & (group == h)
            assert tr.any(1).all() and te.any(1).all()
            inner = dict(b, inner_tr=tr, inner_te=te)
            v = fit(inner, "inner", "one", SEEDS[0])
            v += fit(inner, "inner", "one", SEEDS[1])
            v *= 0.5
            ix = np.where(te)
            for part in np.array_split(np.arange(len(v)), 1 + len(v) // 7000):
                result[ix[0][part], ix[1][part]] = solve(v[part])
            del v
            print(split, h, flush=True)
        assert not result[~train].any()
        out[split] = result
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
