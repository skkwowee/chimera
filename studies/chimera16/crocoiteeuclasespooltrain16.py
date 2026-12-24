"""Fit the same route, focus and damage transfer model on several landmark populations."""

import numpy as np
from crocoiteeuclasebobbingrid16 import expit, fit, labels, risk
from crocoiteeuclasespooldata16 import bobbin, data, folds, read, store, weave

BLOCK = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 1]])


def coefficients(b, src, r, y, code, opts):
    out = {}
    for k, tr, _ in folds(b, src):
        w = tr / np.bincount(r)[r]
        w *= 500 / w.sum(1, keepdims=True)
        out[k + "price"] = fit(np.c_[opts["base"], BLOCK[code]], y, w, 3)
        for tag in ["base", "now"]:
            for name, task, keep, pen in [
                ("any", code > 0, r >= 0, 10),
                ("both", code == 3, code > 0, 10),
                ("one", code == 1, (code == 1) | (code == 2), 10),
                ("win", y, r >= 0, 3),
            ]:
                weight = w[:, keep].copy()
                weight *= 500 / weight.sum(1, keepdims=True)
                out[k + tag + name] = fit(opts[tag][keep], task[keep], weight, pen)
    return out


def estimate(out, k, te, x, tag):
    def score(key):
        w = out[k + tag + key][te]
        return expit(w[:, 0] + (w[:, 1:] * x).sum(1))

    p, j, t = map(score, ["any", "both", "one"])
    mass = np.c_[1 - p, p * (1 - j) * t, p * (1 - j) * (1 - t), p * j]
    return mass, score("win")


def value(out, k, te, x):
    w = out[k + "price"][te]
    base = w[:, 0] + (w[:, 1:-3] * x).sum(1)
    return expit(base[:, None] + w[:, -3:] @ BLOCK.T)


def main():
    b, *_ = data()
    h = read("data", weave)
    opts = dict(risk(h, read("features", weave)))
    out = coefficients(b, h["src"], h["r"], h["win"], labels(h), opts)
    n = int(h["size"])
    ref = read("grid", bobbin)
    for k, _, te in folds(b, h["src"]):
        for tag in ["base", "now"]:
            mass, _ = estimate(out, k, te[:n], opts[tag][:n], tag)
            np.testing.assert_allclose(mass, ref[k + tag], atol=1e-6)
    np.savez(store("train"), **out)


if __name__ == "__main__":
    main()
