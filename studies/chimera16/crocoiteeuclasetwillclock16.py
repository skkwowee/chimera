"""Separate type of immediate death, delayed qualifying kill, and side conditional on the delay."""

import numpy as np
from crocoiteeuclasefilamentfit16 import risk
from crocoiteeuclasehankdistill16 import data, expit, fit, folds, read, weave
from crocoiteeuclaseplyroute16 import designs
from crocoiteeuclasetwillstate16 import ply, store


def main():
    b, *_ = data()
    h = read("data", weave)
    z = read("features", weave)
    x = next(x for name, x in designs(h, z) if name == "focus")
    d = dict(risk(h, z))["now"]
    s = read("state", store)
    support = read("support", ply)
    r = h["r"]
    n = int(h["size"])
    yes = s["state"] > 0
    early = s["early"]
    side = s["state"] == 1
    out = {}
    for k, tr, te in folds(b, h["src"]):

        def predict(x, y, mask, pen=10, tr=tr, te=te):
            w = tr[:, mask] / np.bincount(r[mask])[r[mask]]
            w *= 500 / w.sum(1, keepdims=True)
            c = fit(x[mask], y[mask], w, pen)[te[:n]]
            return expit(c[:, 0] + (c[:, 1:] * x[:n]).sum(1))

        out[k + "gun"] = predict(x, yes, early)
        out[k + "fast"] = predict(x, early, yes)
        out[k + "short"] = predict(x, yes & early, r >= 0)
        out[k + "long"] = predict(x, yes & ~early, ~(yes & early))
        for name, fields in [
            ("base", d),
            ("duel", np.c_[d, support["duel"]]),
            ("support", np.c_[d, support["duel"], support["help"], support["now"]]),
            ("wrong", np.c_[d, support["other"], support["help"], support["wrong"]]),
        ]:
            for when, mask in [("early", early), ("late", ~early)]:
                out[k + name + when] = predict(fields, side, yes & mask)
        print(k, flush=True)
    np.savez(store("clock"), **out)


if __name__ == "__main__":
    main()
