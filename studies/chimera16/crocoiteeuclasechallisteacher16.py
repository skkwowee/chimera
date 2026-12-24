"""Nested teacher targets at the next scheduled snapshot or realized outcome at grid exit."""

import numpy as np
from crocoiteeuclasechallisbase16 import data, expit, fit, load, masks, read, store


def future(a, r, tick, lag):
    base = a["r"].astype(np.int64) * 10**7 + a["tick"]
    order = np.argsort(base)
    now = r.astype(np.int64) * 10**7 + tick
    index = np.searchsorted(base[order], now + lag)
    row = order[index.clip(max=len(order) - 1)]
    ok = (index < len(order)) & (a["r"][row] == r)
    gap = a["tick"][row] - tick
    assert (gap[ok] >= lag).all()
    return row, ok, gap


def main():
    b, d, *_ = data()
    a, o, g, z, c, ix, r, y, h, x, *_ = load()
    tick = o["tick"][ix]
    horizons = [1, 64, 128, 256]
    row, ok, gaps = map(np.column_stack, zip(*(future(a, r, tick, lag) for lag in horizons), strict=True))
    print("eligible", ok.sum(0), "max", np.where(ok, gaps, 0).max(0), flush=True)
    series = d.series.to_numpy()
    block = (
        np.random.default_rng(712).permutation(len(np.unique(series)))[np.unique(series, return_inverse=True)[1]] % 3
    )
    out = dict(row=row, ok=ok, gaps=gaps)
    ref = read("base", store)
    for k, tr, held in masks(b, a, o, ix):
        direct = np.empty((len(tr), len(r)))
        targets = np.empty((len(tr), len(r), len(horizons)))
        for j in [-1, 0, 1, 2]:
            mask = tr & (block[a["r"]] != j)
            w = mask / np.bincount(a["r"])[a["r"]]
            w *= 500 / w.sum(1, keepdims=True)
            coef = fit(a["rich"], a["win"], w, 1)
            pred = expit(coef[:, :1] + coef[:, 1:] @ x.T)
            if j == -1:
                np.testing.assert_allclose(pred[held, np.arange(len(r))], ref[k + "direct"], atol=1e-6)
                out[k + "outer"] = pred
                value = expit(coef[:, :1] + coef[:, 1:] @ a["rich"].T)
                out[k + "future"] = np.where(ok, value[held[:, None], row], y[:, None])
            else:
                use = block[r] == j
                direct[:, use] = pred[:, use]
                value = expit(coef[:, :1] + coef[:, 1:] @ a["rich"].T)
                targets[:, use] = np.where(ok[use], value[:, row[use]], y[use, None])
        out[k + "current"] = direct
        out[k + "target"] = targets
        print(k, flush=True)
    np.savez(store("teacher"), **out)


if __name__ == "__main__":
    main()
