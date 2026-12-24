"""Apply identical fitted coefficients to frozen gaze, frozen coordinates and wrong teammates."""

import numpy as np
from crocoiteeuclasehingeduel16 import expit, fit
from crocoiteeuclasespooltrade16 import data, folds, options, read, store


def main():
    b, *_ = data()
    o = read("data", store)
    f = read("field", store)
    p = read("trade", store)
    i = f["i"]
    r = o["r"][i]
    xs = dict(options(o, f))
    out = {}
    for k, tr, te in folds(b, o["src"][i]):
        weights = tr / np.bincount(r)[r]
        weights *= 500 / weights.sum(1, keepdims=True)
        for task, y in [("reply", f["reply"]), ("hit", f["delay"] <= 32)]:
            w = fit(xs["now"], y, weights, 5)[te]
            for tag in ["now", "old", "fixed", "pre", "swap", "side"]:
                out[k + tag + task] = expit(w[:, 0] + (xs[tag] * w[:, 1:]).sum(1))
            np.testing.assert_allclose(out[k + "now" + task], p[k + "now" + task], atol=1e-7)
            for tag in ["old", "fixed"]:
                a = o["lag"][i] == 0
                np.testing.assert_allclose(out[k + tag + task][a], out[k + "now" + task][a])
    np.savez(store("freeze"), **out)


if __name__ == "__main__":
    main()
