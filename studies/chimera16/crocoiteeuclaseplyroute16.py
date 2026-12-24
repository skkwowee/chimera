"""Compare directed path distance against straight-line proximity and blocked routes."""

import numpy as np
from crocoiteeuclasefilamentfit16 import risk
from crocoiteeuclasehankdistill16 import data, expit, fit, folds, labels, read, weave
from crocoiteeuclaseplywall16 import store


def designs(h, z):
    base = dict(risk(h, z))["now"]
    i, u, _v = h["i"], h["u"], h["v"]
    q = read("nav", store)
    first = np.r_[0, np.flatnonzero(np.diff(i)) + 1]

    def top(val):
        return np.maximum.reduceat(val, first)

    def both(x):
        return np.c_[top(x * (u < 5)), top(x * (u >= 5))]

    route = np.exp(-q["route"][:, -1] / 1000)
    prior = np.exp(-q["route"][:, 0] / 1000)
    near = np.exp(-q["direct"][:, -1] / 640)
    clear = z["now"][:, 4]
    hidden = (1 - clear) * route
    plain = np.c_[base, top(near)]
    yield "feet", plain
    yield "nav", np.c_[base, top(route)]
    yield "joint", np.c_[plain, top(route)]
    yield "side", np.c_[plain, both(route)]
    yield "blind", np.c_[plain, top(hidden), top(near * clear)]
    yield "quality", np.c_[plain, top(route), top(near * ~q["valid"][:, -1])]
    yield "closing", np.c_[plain, top(route), both(route - prior), both(prior - route)]
    yield "focus", np.c_[plain, top(route), both(route * z["now"][:, 0])]
    yield "wrong", np.c_[plain, top(route), both(route * z["wrong"][:, 0])]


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
    np.savez(store("route"), **out)


if __name__ == "__main__":
    main()
