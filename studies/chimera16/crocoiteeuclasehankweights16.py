"""Save matched outer-fold coefficients for isolated per-player gaze updates."""

import numpy as np
from crocoiteeuclasefilamentfit16 import risk
from crocoiteeuclasefilamentpair16 import features
from crocoiteeuclasehankdistill16 import data, fit, folds, labels, read, store, weave


def allocate(x, outcome, mask, i, u, r, tr):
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

    return coef


def main():
    b, *_ = data()
    h = read("data", weave)
    z = read("features", weave)
    x = dict(risk(h, z))["now"]
    px = next(q for name, q in features(h, z) if name == "now")
    i, u, v = h["i"], h["u"], h["v"]
    yes, t, a, j = labels(h)
    y = yes[i] & (u == a[i]) & (v == j[i])
    mask = yes[i] & ((u < 5) == t[i])
    r = h["r"]
    out = {}
    for k, tr, _te in folds(b, h["src"]):
        w = tr / np.bincount(r)[r]
        w *= 500 / w.sum(1, keepdims=True)
        sub = w[:, yes].copy()
        sub *= 500 / sub.sum(1, keepdims=True)
        out[k + "inc"] = fit(x, yes, w, 10)
        out[k + "side"] = fit(x[yes], t[yes], sub, 10)
        out[k + "direct"] = fit(x, h["win"], w, 3)
        out[k + "pair"] = allocate(px, y, mask, i, u, r, tr)
        print(k, flush=True)
    np.savez(store("weights"), **out)


if __name__ == "__main__":
    main()
