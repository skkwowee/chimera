"""Predict any one-to-eight-second pair event. Competing immediate deaths stay in the denominator."""

import numpy as np
from crocoiteeuclasefilamentfit16 import risk
from crocoiteeuclasehankdistill16 import data, expit, fit, folds, labels, read, store, weave


def main():
    b, *_ = data()
    h = read("data", weave)
    z = read("features", weave)
    r = h["r"]
    n = int(h["size"])
    yes, *_ = labels(h)
    early = h["dt"] < 64
    target = yes & ~early
    out = dict(y=target[:n], early=early[:n])
    for name, x in risk(h, z):
        for k, tr, te in folds(b, h["src"]):

            def predict(y, mask, x=x, tr=tr, te=te):
                w = tr[:, mask] / np.bincount(r[mask])[r[mask]]
                w *= 500 / w.sum(1, keepdims=True)
                c = fit(x[mask], y[mask], w, 10)[te[:n]]
                return expit(c[:, 0] + (c[:, 1:] * x[:n]).sum(1))

            fast = predict(early, r >= 0)
            cond = predict(target, ~early)
            out[k + name + "fast"] = fast
            out[k + name + "chain"] = (1 - fast) * cond
            out[k + name + "direct"] = predict(target, r >= 0)
        print(name, flush=True)
    np.savez(store("mass"), **out)


if __name__ == "__main__":
    main()
