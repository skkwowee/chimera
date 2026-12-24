"""Collect inner held-series forecasts from separate races for each outer training mask."""

import numpy as np
import torch
from crocoiteeuclasedimitycache16 import data
from crocoiteeuclasedimitysupport16 import folds, options, pop, read, store, weave
from crocoiteeuclaseglintrate16 import gpu


def all_predictions(x, y, h, r, tr, pen=10):
    count = np.bincount(h)
    slots = np.arange(len(h)) - np.repeat(count.cumsum() - count, count)
    grid = np.full((len(r), count.max()), len(h))
    grid[h, slots] = np.arange(len(h))
    grid = torch.as_tensor(grid, device="cuda")
    X = gpu(np.c_[np.ones(len(x)), x])
    Y = gpu(y)
    weights = tr / np.bincount(r)[r]
    weights *= 500 / weights.sum(1, keepdims=True)
    out = []
    for first in range(0, len(tr), 6):
        mask = gpu(weights[first : first + 6])
        m = mask[:, h]
        scale = m / m.sum(1, keepdims=True)
        reg = (scale @ X.square() - (scale @ X).square()).clamp_min(0.0025) * pen
        reg[:, 0] = 0
        w = torch.zeros_like(reg)
        w[:, 0] = -3

        def predict(w):
            rate = torch.exp(w @ X.T)
            denom = 1 + torch.nn.functional.pad(rate, (0, 1))[:, grid].sum(2)
            return rate / denom[:, h]

        for _ in range(40):
            p = predict(w)
            grad = (m * (p - Y)) @ X + w * reg
            px = p[:, :, None] * X
            avg = torch.nn.functional.pad(px, (0, 0, 0, 1))[:, grid].sum(2)
            hes = X.T @ (m[:, :, None] * px) - avg.transpose(1, 2) @ (mask[:, :, None] * avg) + torch.diag_embed(reg)
            step = torch.linalg.solve(hes, grad[:, :, None])[:, :, 0]
            norm = (step @ X.T).abs().amax(1, keepdim=True)
            w -= step / (norm / 3).clamp_min(1)
            if norm.max().item() < 1e-6:
                break
        assert norm.max().item() < 1e-5
        out.append(predict(w).cpu().numpy())
    return np.vstack(out)


def main():
    b, d, *_ = data()
    a = read("data", weave)
    f = read("field", pop)
    x = dict(options(a, f))["both"]
    h = f["h"]
    r = a["r"]
    s = d.series.to_numpy()[r]
    levels, rev = np.unique(s, return_inverse=True)
    partition = np.random.default_rng(286).permutation(len(levels))[rev] % 3
    out = {}
    for k, tr, _ in folds(b, a["src"]):
        valid = tr & (partition == 0)
        train = tr & ~valid
        assert not np.intersect1d(s[valid.any(0)], s[train.any(0)]).size
        no_early = np.bincount(h, f["y"][:, 0]) == 0
        early = all_predictions(x, f["y"][:, 0], h, r, train)
        late = all_predictions(x, f["y"][:, 1], h, r, train & no_early)
        total = np.stack([np.bincount(h, q) for q in early])
        out[k + "pred"] = late * (1 - total[:, h])
        out[k + "valid"] = valid
        print(k, valid.sum(1).min(), valid.sum(1).max(), flush=True)
    np.savez(store("inner"), **out)


if __name__ == "__main__":
    main()
