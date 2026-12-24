"""Conditional logit with a null alternative and one edge per directed live pair."""

import numpy as np
import torch
from crocoiteeuclaseglintrate16 import gpu
from crocoiteeuclasevoilefit16 import data, folds, read, spool, store


def labels(g):
    h = g["h"]
    n = len(g["ix"])
    out = []
    for name, horizon in [("aim", 64), ("hit", 64), ("kill", 128)]:
        dt = g[name]
        first = np.full(n, 9999)
        np.minimum.at(first, h, dt)
        yes = (dt == first[h]) & (dt <= horizon)
        out.append(yes & (np.bincount(h, yes)[h] == 1))
    return np.column_stack(out)


def designs(g):
    def pair(key):
        z = g[key]
        return np.c_[z, z[g["reverse"]]]

    base = np.c_[g["state"], g["state"][g["reverse"]][:, [3, 5, 6, 8, 9]]]
    yield "base", base
    motion = np.c_[base, pair("nowmove")]
    yield "motion", motion
    for name in ["swap", "old", "pre", "now"]:
        yield name, np.c_[motion, pair(name)]
    now = np.c_[motion, pair("now")]
    for tag in ["nowhelp", "swaphelp", "nowcue", "swapcue", "damage"]:
        yield tag, np.c_[now, pair(tag)]


def fit(x, y, h, r, tr, te, pen=10):
    count = np.bincount(h)
    slots = np.arange(len(h)) - np.repeat(count.cumsum() - count, count)
    grid = np.full((len(r), count.max()), len(h))
    grid[h, slots] = np.arange(len(h))
    grid = torch.as_tensor(grid, device="cuda")
    X = gpu(np.c_[np.ones(len(x)), x])
    Y = gpu(y)
    weights = tr / np.bincount(r)[r]
    weights *= 500 / weights.sum(1, keepdims=True)
    out = np.zeros(len(h))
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
        ids = np.flatnonzero((te[h] >= first) & (te[h] < first + len(w)))
        out[ids] = predict(w).cpu().numpy()[te[h[ids]] - first, ids]
    assert (out > 0).all() and np.bincount(h, out).max() < 1
    return out


def main():
    b, *_ = data()
    o = read("data", spool)
    g = read("grid", store)
    ix = g["ix"]
    y = labels(g)
    out = dict(y=y)
    print(len(ix), len(y), y[o["core"][ix[g["h"]]]].sum(0), flush=True)
    for tag, x in designs(g):
        for k, tr, te in folds(b, o["src"][ix]):
            out[k + tag] = np.column_stack([fit(x, a, g["h"], o["r"][ix], tr, te) for a in y.T])
        print(tag, flush=True)
    np.savez(store("race"), **out)


if __name__ == "__main__":
    main()
