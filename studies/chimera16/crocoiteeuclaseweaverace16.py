"""Predict first eligible death, timing and a matched direct T win forecast."""

import numpy as np
from crocoiteeuclasehingeduel16 import fit
from crocoiteeuclaseweavedata16 import data, folds, read, store
from scipy.special import expit


def risk(h, z):
    i, u = h["i"], h["u"]
    start = np.r_[0, np.flatnonzero(np.diff(i)) + 1]

    def peak(x):
        return np.maximum.reduceat(x, start, axis=0)

    def features(key):
        p = z[key]

        def byside(team):
            return peak(p[:, [0, 2, 4, 6]] * ((u < 5) == team)[:, None])

        return np.c_[byside(True), byside(False)]

    base = h["rich"]
    yield "base", base
    for key in ["now", "old", "fixed", "wrong", "moved"]:
        yield key, np.c_[base, features(key)]

    def activity(key):
        p = z[key].astype(float)
        return peak(p[:, :2] * z["now"][:, 2, None])

    yield "sound", np.c_[base, features("now"), activity("sound")]
    yield "other", np.c_[base, features("now"), activity("other")]


def predict(x, y, i, tr, te, r, pen=3):
    w = tr[:, i] / np.bincount(r)[r[i]]
    w *= 500 / w.sum(1, keepdims=True)
    a = fit(x[i], y[i], w, pen)[te]
    return expit(a[:, 0] + (a[:, 1:] * x[: len(te)]).sum(1))


def main():
    b, *_ = data()
    h = read("data", store)
    z = read("features", store)
    out = {}
    for tag, x in risk(h, z):
        for k, tr, te in folds(b, h["src"]):
            for task, y in [("win", h["win"]), ("first", h["yes"]), ("early", h["dt"] <= 64)]:
                i = np.flatnonzero(h["yes"]) if task == "early" else np.arange(len(y))
                out[k + tag + task] = predict(x, y, i, tr, te[: int(h["size"])], h["r"])
        print(tag, flush=True)
    np.savez(store("race"), **out)


if __name__ == "__main__":
    main()
