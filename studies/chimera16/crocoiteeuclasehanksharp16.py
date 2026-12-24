"""Disentangle fine aim, opponent HP and range for fast deaths and longer round transfer."""

import numpy as np
from crocoiteeuclasefilamentfit16 import risk
from crocoiteeuclasehankdistill16 import data, expit, fit, folds, labels, read, store, weave
from crocoiteeuclaselumenfield16 import rotate


def designs(h, z):
    x = dict(risk(h, z))["now"]
    i, u, v = h["i"], h["u"], h["v"]
    start = np.r_[0, np.flatnonzero(np.diff(i)) + 1]

    def peak(a):
        return np.maximum.reduceat(a, start)

    def both(a):
        return np.c_[peak(a * (u < 5)), peak(a * (u >= 5))]

    a = z["now"][:, 2]
    near = z["state"][:, 4]
    weak = 1 - z["state"][:, 10]
    alt = rotate(h["x"][:, -1, :, 0] > 0)
    np.testing.assert_allclose(weak, 1 - h["x"][i, -1, v, 0] / 100, atol=1e-6)
    yield "sharp", np.c_[x, both(a**3)]
    yield "weak", np.c_[x, both(a * weak)]
    yield "swap", np.c_[x, both(a * (1 - h["x"][i, -1, alt[i, v], 0] / 100))]
    yield "near", np.c_[x, both(a * near)]
    yield "all", np.c_[x, both(a**3), both(a * near), both(a * weak)]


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
    np.savez(store("sharp"), **out)


if __name__ == "__main__":
    main()
