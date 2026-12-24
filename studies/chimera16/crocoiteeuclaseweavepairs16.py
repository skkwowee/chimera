"""Score the first pair given time, and the full pair-time law without observing the future."""

import numpy as np
import pandas as pd
from crocoiteeuclasecleatcount16 import folds
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasevanesector16 import OUT, data, read
from crocoiteeuclaseweavechoice16 import distribution, features


def store(k):
    return OUT / ("crocoiteeuclaseweave" + k + "-local.npz")


def main():
    b, d, src, n, f, a, count, route = data()
    rows = []

    h = read("data", store)
    z = read("features", store)
    race = read("race", store)
    q = read("choice", store)
    r = n["r"]
    N = len(r)
    m = np.searchsorted(h["i"], N)
    i = h["i"][:m]
    v = h["v"][:m]
    u = h["u"][:m]
    j = np.arange(N)
    yes = h["yes"][:N]
    late = (h["dt"][:N] > 64).astype(int)
    truth = z["yes"][:m]
    start = np.r_[0, np.flatnonzero(np.diff(i)) + 1]

    def total(x):
        return np.add.reduceat(x, start, axis=0)

    def loss(p):
        hit = total(p * truth)
        pair = 1 + total(p**2) - 2 * hit
        top = hit == np.maximum.reduceat(p, start)

        def slot(k):
            mass = np.bincount(i * 10 + k, weights=p, minlength=N * 10).reshape(N, 10)
            return 1 + (mass**2).sum(1) - 2 * total(mass[i, k] * truth)

        return np.c_[pair, slot(u), slot(v), ~top, -np.log(hit.clip(1e-12))]

    tags = ["base", "now", "wrong", "old", "fixed", "moved", "sound", "other", "help"]
    tests = [("now", tag) for tag in tags if tag != "now"] + [("sound", "other")]
    for k, _, te in folds(b, src):
        values = {}
        full = {}
        for tag in tags:
            prob = distribution(h, features(z, tag), q[k + tag], te)
            values[tag] = loss(prob[np.arange(m), late[i]])
            key = k + ("now" if tag == "help" else tag)
            first = race[key + "first"]
            early = race[key + "early"]
            mass = prob * np.c_[first * early, first * (1 - early)][i]
            y = truth[:, None] & (np.arange(2) == late[i, None])
            err = total(((mass - y) ** 2).sum(1)) + (first - yes) ** 2
            pair = total((mass.sum(1) - truth) ** 2) + (first - yes) ** 2
            full[tag] = np.c_[err, pair]
        compare(
            rows, d, r, yes, 0, "conditional", k[:-1], values, tests, ["pair", "killer", "victim", "miss", "logloss"]
        )
        compare(rows, d, r, j >= 0, 0, "all", k[:-1], full, tests, ["joint", "pair"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseweavepairs.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
