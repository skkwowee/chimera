"""Match the four projected pair features using stationary and velocity-free visibility."""

import numpy as np
from crocoiteeuclasedimitycache16 import data
from crocoiteeuclasedimitysupport16 import fit, folds, pop, read, store, weave
from crocoiteeuclasepoplinfit16 import designs


def features(a, f):
    opts = dict(designs(f))
    x = opts["now"]
    fan = read("fan", store)["line"]
    line = fan.mean(2)
    wall = a["wall0"][a["i"], a["u"], a["v"]].astype(float)

    def probe(early, late):
        def best(value, idx):
            out = np.zeros(len(f["h"]))
            np.maximum.at(out, idx, value)
            return out

        focus = f["focus"]
        return np.c_[
            best(early * focus, f["sender"]),
            best(late * focus, f["sender"]),
            best(late * f["near"], f["sender"]),
            best(late * focus, f["receiver"]),
        ]

    geo = probe(line[:, 0], line[:, 1])
    static = probe(wall, wall)[:, [0, 2, 3]]
    geo = np.c_[static, geo]
    drift = opts["linedrift"][:, -4:]
    wrong = opts["linewrong"][:, -4:]
    lag = read("lag", pop)["lag"]
    past = probe(lag[:, :2].mean(1), lag[:, 2:].mean(1))
    yield "still", np.c_[x, static]
    yield "shape", np.c_[x, geo]
    yield "joint", np.c_[x, geo, drift]
    yield "wrong", np.c_[x, geo, wrong]
    yield "earlier", np.c_[x, geo, past]
    rev = read("lag", pop)["reverse"]
    yield "reverse", np.c_[x, geo, probe(rev[:, :2].mean(1), rev[:, 2:].mean(1))]
    yield "change", np.c_[x, geo, past, drift - past]


def main():
    b, *_ = data()
    a = read("data", weave)
    f = read("field", pop)
    out = {}
    for name, x in features(a, f):
        for k, tr, te in folds(b, a["src"]):
            out[k + name] = fit(x, f["y"][:, 3], f["h"], a["r"], tr, te)
        print(name, flush=True)
    np.savez(store("victim"), **out)


if __name__ == "__main__":
    main()
