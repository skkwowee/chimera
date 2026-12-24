"""Cross-fitted scheduled value targets, including last snapshots."""

import numpy as np
from crocoiteeuclasechallisteacher16 import data, expit, fit, future, load, masks, store


def main():
    b, d, *_ = data()
    a, o, g, z, c, ix, *_ = load()
    r = a["r"]
    tick = a["tick"]
    y = a["win"]
    series = d.series.to_numpy()
    block = (
        np.random.default_rng(712).permutation(len(np.unique(series)))[np.unique(series, return_inverse=True)[1]] % 3
    )
    horizons = [1, 128, 256]
    row, ok, gap = map(np.column_stack, zip(*(future(a, r, tick, lag) for lag in horizons), strict=True))
    print(ok.sum(0), np.where(ok, gap, 0).max(0), flush=True)
    out = dict(ok=ok, row=row)
    for k, tr, _ in masks(b, a, o, ix):
        pred = np.zeros(tr.shape)
        for j in range(3):
            mask = tr & (block[r] != j)
            w = mask / np.bincount(r)[r]
            w *= 500 / w.sum(1, keepdims=True)
            coef = fit(a["rich"], y, w, 1)
            use = block[r] == j
            pred[:, use] = expit(coef[:, :1] + coef[:, 1:] @ a["rich"][use].T)
        out[k + "teacher"] = pred
        print(k, flush=True)
    np.savez(store("grid"), **out)


if __name__ == "__main__":
    main()
