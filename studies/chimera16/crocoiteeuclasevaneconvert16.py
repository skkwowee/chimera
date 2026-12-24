"""Price imminent LOS at training time only. Forecast damage before seeing the outcome."""

import numpy as np
from crocoiteeuclasecleatcount16 import fit
from crocoiteeuclasevaneguard16 import data, folds, options, predict, read, store
from scipy.special import expit


def main():
    b, d, src, n, f, a, count, route = data()
    s = read("leave", store)
    q = read("line", store)
    ix = q["ix"]
    i = s["i"][ix]
    x = options(n, f, s, a, count)["current"][ix]
    y = q["hit"][ix] <= 128
    out = {}
    for k, tr, te in folds(b, src):
        for name in ["own", "line", "both"]:
            truth = q[name][ix] <= 64
            w = fit(np.c_[x, truth], y, tr[:, i], 150)[te[i]]
            off = w[:, 0] + (w[:, 1:-1] * x).sum(1)
            low = expit(off)
            high = expit(off + w[:, -1])
            for source in ["real", "wrong", "past", "motion"]:
                out[k + name + source] = low + (high - low) * q[k + source + name]
        for pen in [30, 150, 500]:
            out[k + str(pen)] = predict(x, y, tr[:, i], te[i], pen)
    np.savez(store("convert"), **out)


if __name__ == "__main__":
    main()
