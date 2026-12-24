"""Matched approach controls for defuse initiation and final victory."""

import numpy as np
from crocoiteeuclasewanelaw16 import data, folds, predict, read, store


def main():
    b, d, src, n, f, a, count, route = data()
    future = read("reach", store)
    targets = {"win": b["win"][src], "tap": a["tap"] <= 320}
    out = {}
    for name, x in future.items():
        if name[-1] != "2" and not name.startswith("toward"):
            continue
        for k, tr, te in folds(b, src):
            for task, y in targets.items():
                out[k + name + task] = predict(np.c_[route, x], y, tr, te, 100)
        print(name)
    np.savez(store("forecast"), **out)


if __name__ == "__main__":
    main()
