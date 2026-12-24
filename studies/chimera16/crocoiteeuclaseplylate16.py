"""Predict any one-to-eight-second pair event. Competing immediate deaths stay in the denominator."""

import numpy as np
from crocoiteeuclasehankdistill16 import data, expit, fit, folds, labels, read, weave
from crocoiteeuclaseplyroute16 import designs
from crocoiteeuclaseplywall16 import store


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
    for name, x in designs(h, z):
        if name not in ["feet", "joint", "nav", "focus", "wrong", "closing"]:
            continue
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
    np.savez(store("late"), **out)


if __name__ == "__main__":
    main()
