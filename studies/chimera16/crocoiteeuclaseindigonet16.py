"""Shared intensity or opposed side intensity on the same projected process.
Marginal likelihood integrates a mean-one latent factor per landmark."""

import numpy as np
from crocoiteeuclaseflankscore16 import OUT
from crocoiteeuclasehelixcast16 import RAY, design
from crocoiteeuclasehelixnet16 import DATA, SEEDS, SPLITS, exposure, gpu, torch

FILE = OUT / "crocoiteeuclaseindigonet-local.npz"
MODES = ("mild", "half", "wide", "tilt", "tempo", "independent")


def factors(mode):
    level = {"mild": 0.25, "wide": 0.75}.get(mode, 0.5)
    base = np.ones((10, 5, 4), "f")
    if mode == "tilt":
        base[5:] *= -1
    if mode == "tempo":
        base[:, :, 2:] *= -1
    if mode == "independent":
        return np.stack(
            [1 + level * np.r_[np.full(5, i), np.full(5, j)][:, None, None] * base for i in (-1, 1) for j in (-1, 1)]
        ).astype("f")
    return np.stack([1 - level * base, 1 + level * base])


def fit(b, split, mode, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tr, te = b[split + "_tr"], b[split + "_te"]
    n = len(tr)
    bins = {"fixed": 1, "quarter": 8}.get(mode, 4)
    x = gpu(b["x"])
    length, y = map(gpu, exposure(b, bins, mode))
    live = gpu(b["mask"])
    mult = gpu(factors(mode))
    gain = mult.log().flatten(1).T
    scale = mult.flatten(1).T

    def new(k, h, factor=0.0):
        return torch.nn.Parameter(torch.randn(n, k, h, device="cuda") * factor)

    deep = mode != "linear"
    params = [new(x.shape[-1], bins)]
    if deep:
        params.extend([new(x.shape[-1], 12, x.shape[-1] ** -0.5), new(12, bins, 0.05)])
    avg = [torch.zeros_like(w) for w in params]
    opt = torch.optim.AdamW(params, lr=0.022 if deep else 0.05, weight_decay=0.15, fused=True)
    draws = gpu(np.stack([rng.choice(np.flatnonzero(t), (300, 32)) for t in tr]))

    def run(idx, weights, training):
        inputs = x[idx].flatten(1, 3)
        raw = inputs @ weights[0]
        if deep:
            hidden = torch.nn.functional.silu(inputs @ weights[1])
            raw = raw + torch.nn.functional.dropout(hidden, 0.2, training) @ weights[2]
        # Smoothly limit the log intensity at unusually large values.
        logits = raw.reshape(*idx.shape, 10, 5, bins) - 3 - np.log(bins)
        return (logits - torch.nn.functional.softplus(logits - 1)).masked_fill(~live[idx].unsqueeze(4), -50)

    for step, idx in enumerate(draws.unbind(1)):
        lograte = run(idx, params, True)
        events = y[idx]
        common = (lograte * events).sum((2, 3, 4))
        score = events.flatten(2) @ gain - (lograte.exp() * length[idx]).flatten(2) @ scale
        loss = -(common + score.logsumexp(2)).sum() / 32
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step >= 150:
            for a, w in zip(avg, params, strict=True):
                a += w.detach() / 150
    out = np.zeros((len(x), 10, 5, bins), dtype="f")
    ids = np.stack([np.resize(np.flatnonzero(k), te.sum(1).max()) for k in te])
    for part in np.array_split(ids, 1 + ids.shape[1] // 64, axis=1):
        out[part] = run(gpu(part), avg, False).exp().cpu().numpy()
    out[~b["mask"]] = 0
    assert np.isfinite(out).all()
    return out


def main():
    torch.use_deterministic_algorithms(True)
    with np.load(DATA) as a, np.load(RAY) as r:
        b = dict(a)
        b["x"] = design(b, r["projection"], "project")
    out = {}
    for split in SPLITS:
        for mode in MODES:
            out[split + "_" + mode] = np.mean([fit(b, split, mode, seed) for seed in SEEDS], axis=0)
            print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
