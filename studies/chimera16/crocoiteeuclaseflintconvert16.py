"""Separate opening, delayed opening and no opening. Price by training damage."""

import numpy as np
from crocoiteeuclasecleatcount16 import fit
from crocoiteeuclaseflintmodel16 import data, designs, folds, options, read, store, vane
from scipy.special import expit


def main():
    b, d, src, n, f, a, count, route = data()
    p = read("probe", store)
    e = read("events", store)
    model = read("model", store)
    ix = read("line", vane)["ix"]
    x = options(n, f, read("leave", vane), a, count)["current"][ix]
    i = p["i"][model["idx"]]
    inputs = dict(designs(p, model["idx"], x))
    target = e["hit"] <= 128
    early = e["exposure"] <= 16
    reveal = e["exposure"] <= 64
    out = {}
    for name in ["room", "both"]:
        z = inputs[name]
        for k, tr, te in folds(b, src):
            w = fit(np.c_[z, early, reveal], target, tr[:, i], 200)[te[i]]
            off = w[:, 0] + (z * w[:, 1:-2]).sum(1)
            prices = expit(off[:, None] + w[:, -2:] @ np.array([[0, 0, 1], [0, 1, 1]]))
            for tag in ["both", "room", "base"]:
                u = model[k + tag + "open"]
                v = model[k + tag + "early"].clip(0, u)
                out[k + name + tag] = (prices * np.c_[1 - u, u - v, v]).sum(1)
        print(name)
    np.savez(store("convert"), **out)


if __name__ == "__main__":
    main()
