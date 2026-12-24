"""Neural discrete survival over ordered intervals. Only observed at-risk labels contribute."""

import numpy as np
from crocoiteeuclaseavignonnet16 import BASE, cache, data, fit, folds, read, weave


def main():
    b, *_ = data()
    a = read("data", weave)
    z = read("field", cache)
    dt = a["dt"]
    out = {}
    for tag, cuts in [("single", [128]), ("two", [32, 128]), ("four", [16, 32, 64, 128]), ("even", [32, 64, 96, 128])]:
        x = np.concatenate([z[name] for name in (BASE + " signal").split()], 1)
        ends = np.asarray(cuts)
        starts = np.r_[0, ends[:-1]]
        mask = dt[:, None] > starts
        valid = mask & (dt[:, None] <= ends)
        np.testing.assert_array_equal(valid.sum(1), dt <= 128)
        for k, tr, te in folds(b, a["src"]):
            curves = []
            for seed in (29, 190):
                p = fit(x, valid, a["r"], tr, te, mask, seed, (100,))[100]
                curves.append(1 - np.cumprod(1 - p, axis=1))
            mean = np.mean(curves, 0)
            out[k + tag] = mean[:, ::-1]
        print(tag, flush=True)
    np.savez(cache("hazard"), **out)


if __name__ == "__main__":
    main()
