"""Test whether the nearest engagement is screened by geometry or smoke."""

import numpy as np
from crocoiteeuclasefilamentfit16 import risk
from crocoiteeuclasehankdistill16 import OUT, data, expit, fit, folds, labels, read, weave


def store(k):
    return OUT / ("crocoiteeuclaseply" + k + "-local.npz")


def designs(h, z):
    base = dict(risk(h, z))["now"]
    i, u, v = h["i"], h["u"], h["v"]
    first = np.r_[0, np.flatnonzero(np.diff(i)) + 1]

    def top(val):
        return np.maximum.reduceat(val, first)

    near = z["state"][:, 4]
    wall = h["wall0"][i, u, v]
    smoke = h["smoke0"][i, u, v]
    clear = wall & ~smoke
    yield "blind", np.c_[base, top(near * ~wall)]
    yield "open", np.c_[base, top(near * clear)]
    yield "split", np.c_[base, top(near * ~wall), top(near * clear), top(near * wall * smoke)]
    yield "screen", np.c_[base, top(near), top(near * clear)]
    old = h["x"][i, 0, u, 2:5] - h["x"][i, 0, v, 2:5]
    prior = np.exp(-np.linalg.norm(old, axis=1) / 640)
    yield "prior", np.c_[base, top(prior)]
    yield "closing", np.c_[base, top(near), top(near - prior), top(prior - near)]


def main():
    b, *_ = data()
    h = read("data", weave)
    z = read("features", weave)
    r = h["r"]
    n = int(h["size"])
    yes, t, *_ = labels(h)
    early = h["dt"] < 64
    out = {}
    for name, x in designs(h, z):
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
    np.savez(store("wall"), **out)


if __name__ == "__main__":
    main()
