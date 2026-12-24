"""Fit directed pair selection conditional on scoring side using winner vs alternative comparisons."""

import numpy as np
from crocoiteeuclasefilamentfit16 import data, fit, folds, labels, read, store, weave


def features(h, z):
    i, u, v = h["i"], h["u"], h["v"]
    x = h["x"].astype(float)
    d = x[i, -1, v, 2:5] - x[i, -1, u, 2:5]
    d /= np.linalg.norm(d, axis=1, keepdims=True).clip(1)

    def movement(w, unit):
        move = (x[i, -1, w, 2:5] - x[i, 0, w, 2:5]) / 128
        return np.c_[np.linalg.norm(move, axis=1), (move * unit).sum(1)]

    state = z["state"][:, 4:]
    yield "space", state
    base = np.c_[state, movement(u, d), movement(v, -d)]
    yield "motion", base
    for name in ["now", "old", "fixed", "wrong", "moved"]:
        yield name, np.c_[base, z[name]]
    now = np.c_[base, z["now"]]
    for name in ["sound", "other", "help", "fake"]:
        yield name, np.c_[now, z[name]]


def allocation(x, outcome, mask, i, u, r, tr, te, n):
    group = 2 * i + (u >= 5)
    first = np.r_[0, np.flatnonzero(np.diff(group)) + 1]
    np.testing.assert_array_equal(group[first], np.arange(len(first)))
    sel = np.flatnonzero(mask & ~outcome)
    winner = np.zeros(len(first), int)
    win = np.flatnonzero(outcome)
    winner[group[win]] = win
    matched = winner[group[sel]]
    assert outcome[matched].all()
    diff = x[matched] - x[sel]
    event = i[sel]
    count = np.bincount(event)
    ids = np.flatnonzero(count)
    weight = tr[:, event] / (count[event] * np.bincount(r[ids])[r[event]])
    weight *= 250 / weight.sum(1, keepdims=True)
    coef = fit(np.vstack([diff, -diff]), np.repeat([1.0, 0.0], len(sel)), np.hstack([weight, weight]), 5)
    score = (coef[te[i], 1:] * x).sum(1)
    p = np.exp(score - np.maximum.reduceat(score, first)[group])
    prob = p / np.add.reduceat(p, first)[group]
    np.testing.assert_allclose(np.add.reduceat(prob, first), 1)
    return prob[i < n]


def main():
    b, *_ = data()
    h = read("data", weave)
    z = read("features", weave)
    i, u, v = h["i"], h["u"], h["v"]
    yes, t, a, j = labels(h)
    y = yes[i] & (u == a[i]) & (v == j[i])
    mask = yes[i] & ((u < 5) == t[i])
    np.testing.assert_array_equal(np.bincount(i, weights=y), yes)
    n = int(h["size"])
    out = dict(i=i[i < n], u=u[i < n], v=v[i < n], y=y[i < n])
    for name, x in features(h, z):
        for k, tr, te in folds(b, h["src"]):
            out[k + name] = allocation(x, y, mask, i, u, h["r"], tr, te, n)
        print(name, flush=True)
    np.savez(store("pair"), **out)


if __name__ == "__main__":
    main()
