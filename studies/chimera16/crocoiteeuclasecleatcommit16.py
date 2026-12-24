"""Predict objective commitment, short-term defuse starts and victory with matched route histories."""

import numpy as np
from crocoiteeuclasecleatcount16 import balance, data, folds, predict, read, store


def options(route, s):
    yield "route", route
    context = np.c_[route, s["context"]]
    yield "context", context
    for h in ["1", "2", "4", "8"]:
        ctrl = np.c_[context, s["pace" + h]]
        yield "move" + h, np.c_[ctrl, s["move" + h]]
        if h == "4":
            yield "pace", ctrl
            yield "swap", np.c_[ctrl, s["swap4"]]
            yield "speed", np.c_[ctrl, s["speed4"]]
            yield "both", np.c_[ctrl, s["move4"], s["move1"]]


def main():
    b, d, src, n, f, a, count, route = data()
    s = read("march", store)
    out = {}
    for name, x in options(route, s):
        for k, tr, te in folds(b, src):
            wt = balance(tr, n["r"])
            win = predict(x, b["win"][src], wt, te, 100)
            tap = predict(x, a["tap"] <= 320, wt, te, 100)
            start = predict(x, a["tap"] < 9999, wt, te, 100)
            out[k + name] = np.c_[win, tap, start]
        print(name)
    np.savez(store("commit"), **out)


if __name__ == "__main__":
    main()
