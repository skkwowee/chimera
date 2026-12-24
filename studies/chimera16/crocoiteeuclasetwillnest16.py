"""Nested series calibration. Save only inner model coefficients, never a global OOF calibration pool."""

import numpy as np
from crocoiteeuclasehankdistill16 import data, fit, folds, read, weave
from crocoiteeuclaseplyallocate16 import choices
from crocoiteeuclaseplyroute16 import designs
from crocoiteeuclasetwillstate16 import ply, store


def panel(h, s):
    z = read("features", weave)
    x = next(x for name, x in designs(h, z) if name == "focus")
    ix = np.flatnonzero(h["u"] < 5)
    i, u, v = [h[key][ix] for key in ["i", "u", "v"]]
    xp = next(x for tag, x in choices(h, z, read("aim", ply), ix) if tag == "route")
    a, j = s["a"], s["v"]
    y = (s["state"] > 0) & ~s["early"]
    pair = y[i] & (((a[i] == u) & (j[i] == v)) | ((a[i] == v) & (j[i] == u)))
    np.testing.assert_array_equal(np.bincount(i, weights=pair), y)
    return x, xp, i, y, pair


def pairfit(x, win, i, r, tr):

    idx = np.full(len(r), -1)
    idx[i[win]] = np.flatnonzero(win)
    sel = np.flatnonzero((idx[i] >= 0) & ~win)
    event = i[sel]
    diff = x[idx[event]] - x[sel]
    count = np.bincount(event)
    ids = np.flatnonzero(count)
    weight = tr[:, event] / (count[event] * np.bincount(r[ids])[r[event]])
    weight *= 250 / weight.sum(1, keepdims=True)
    coef = fit(np.vstack([diff, -diff]), np.repeat([1.0, 0.0], len(sel)), np.hstack([weight, weight]), 5)

    return coef


def main():
    b, d, *_ = data()
    h = read("data", weave)
    s = read("state", store)
    x, xp, i, y, pair = panel(h, s)
    r = h["r"]
    series, g = np.unique(d.series.to_numpy()[r], return_inverse=True)
    inner = np.random.default_rng(6154).permutation(len(series))[g] % 3
    out = dict(inner=inner)
    for k, tr, te in folds(b, h["src"]):
        assert not tr[te, np.arange(len(r))].any()
        for group in range(3):
            key = k + str(group)
            train = tr & (inner != group)
            for label, mask, t in [("fast", r >= 0, s["early"]), ("cond", ~s["early"], y)]:
                w = train[:, mask] / np.bincount(r[mask])[r[mask]]
                w *= 500 / w.sum(1, keepdims=True)
                out[key + label] = fit(x[mask], t[mask], w, 10)
            out[key + "pair"] = pairfit(xp, pair, i, r, train)
            print(key, flush=True)
    np.savez(store("nest"), **out)


if __name__ == "__main__":
    main()
