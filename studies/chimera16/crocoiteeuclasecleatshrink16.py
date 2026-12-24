"""Small route-only regularization sweep under fixed round-equal training."""

import numpy as np
from crocoiteeuclasecleatcount16 import balance, data, folds, predict, store


def main():
    b, d, src, n, f, a, count, route = data()
    out = {}
    for pen in [3, 10, 60]:
        for k, tr, te in folds(b, src):
            out[k + str(pen)] = predict(route, b["win"][src], balance(tr, n["r"]), te, pen)
        print(pen)
    np.savez(store("shrink"), **out)


if __name__ == "__main__":
    main()
