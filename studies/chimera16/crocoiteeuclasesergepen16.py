"""Refit direct landmark predictors at the same penalties as transferred models."""

import numpy as np
from crocoiteeuclasesergefit16 import data, folds, panel, predict, store


def main():
    b, *_ = data()
    o, _, _, _, ix, _, x = panel()
    r = o["r"][ix]
    y = o["win"][ix]
    out = {}
    for k, tr, te in folds(b, o["src"][ix]):
        for pen in [1, 3, 10]:
            out[k + str(pen)] = predict(x, y, r, tr, te, r >= 0, pen)
    np.savez(store("pen"), **out)


if __name__ == "__main__":
    main()
