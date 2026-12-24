"""Estimate unordered pair allocation directly on events at least one second away."""

import numpy as np
from crocoiteeuclasefilamentpair16 import features
from crocoiteeuclasehankdistill16 import data, fit, folds, labels, read, store, weave


def allocate(x, win, i, r, tr, te, n):
    first = np.r_[0, np.flatnonzero(np.diff(i)) + 1]
    np.testing.assert_array_equal(i[first], np.arange(len(r)))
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
    score = (coef[te[i], 1:] * x).sum(1)
    p = np.exp(score - np.maximum.reduceat(score, first)[i])
    prob = p / np.add.reduceat(p, first)[i]
    np.testing.assert_allclose(np.add.reduceat(prob, first), 1)
    return prob[i < n]


def main():
    b, *_ = data()
    h = read("data", weave)
    z = read("features", weave)
    n = int(h["size"])
    ix = np.flatnonzero(h["u"] < 5)
    i, u, v = [h[key][ix] for key in ["i", "u", "v"]]
    yes, _, a, j = labels(h)
    y = yes[i] & (((a[i] == u) & (j[i] == v)) | ((a[i] == v) & (j[i] == u)))
    np.testing.assert_array_equal(np.bincount(i, weights=y), yes)
    late = y & (h["dt"][i] >= 64)
    out = dict(i=i[i < n], u=u[i < n], v=v[i < n], y=late[i < n])
    for tag, x in features(h, z):
        if tag in ["fake", "help", "space"]:
            continue
        for k, tr, te in folds(b, h["src"]):
            out[k + tag] = allocate(x[ix], late, i, h["r"], tr, te, n)
            if tag == "now":
                out[k + "any"] = allocate(x[ix], y, i, h["r"], tr, te, n)
        print(tag, flush=True)
    np.savez(store("pair"), **out)


if __name__ == "__main__":
    main()
