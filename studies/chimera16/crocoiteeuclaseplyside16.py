"""Predict the side of the next qualifying kill given it occurs, plus direct round winners."""

import numpy as np
from crocoiteeuclasefilamentfit16 import risk
from crocoiteeuclasehankdistill16 import data, expit, fit, folds, labels, read, weave
from crocoiteeuclaseplywall16 import store


def main():
    b, *_ = data()
    h = read("data", weave)
    z = read("features", weave)
    base = dict(risk(h, z))["now"]
    n = int(h["size"])
    r = h["r"]
    yes, t, *_ = labels(h)
    groups = read("support", store)
    groups["roles"] = np.c_[groups["duel"], groups["help"], groups["now"], groups["aim"]]
    groups["placebo"] = np.c_[groups["other"], groups["flat"], groups["wrong"], groups["aim"]]
    out = {}
    for name, extra in groups.items():
        x = np.c_[base, extra]
        for k, tr, te in folds(b, h["src"]):
            for label, mask, y, pen in [("side", yes, t, 10), ("direct", r >= 0, h["win"], 3)]:
                w = tr[:, mask] / np.bincount(r[mask])[r[mask]]
                w *= 500 / w.sum(1, keepdims=True)
                c = fit(x[mask], y[mask], w, pen)[te[:n]]
                out[k + name + label] = expit(c[:, 0] + (c[:, 1:] * x[:n]).sum(1))
        print(name, flush=True)
    np.savez(store("side"), **out)


if __name__ == "__main__":
    main()
