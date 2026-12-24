"""Refit route plus gaze models for actual and control approach bearings."""

import numpy as np
from crocoiteeuclasehankdistill16 import data, expit, fit, folds, labels, read, weave
from crocoiteeuclaseplywall16 import store


def main():
    b, *_ = data()
    h = read("data", weave)

    r = h["r"]
    n = int(h["size"])
    yes, t, *_ = labels(h)
    early = h["dt"] < 64
    out = {}
    for name, x in read("lane", store).items():
        for k, tr, te in folds(b, h["src"]):

            def predict(y, mask, x=x, tr=tr, te=te, pen=10):
                w = tr[:, mask] / np.bincount(r[mask])[r[mask]]
                w *= 500 / w.sum(1, keepdims=True)
                c = fit(x[mask], y[mask], w, pen)[te[:n]]
                return expit(c[:, 0] + (c[:, 1:] * x[:n]).sum(1))

            out[k + name + "fast"] = predict(early, r >= 0)
            p = predict(yes, r >= 0)
            side = predict(t, yes)
            out[k + name + "mass"] = np.c_[1 - p, p * side, p * (1 - side)]
            out[k + name + "direct"] = predict(h["win"], r >= 0, pen=3)
        print(name, flush=True)
    np.savez(store("angle"), **out)


if __name__ == "__main__":
    main()
