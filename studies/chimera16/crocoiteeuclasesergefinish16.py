"""Exact no-attempt branch plus forecast initiation and conditional conversion."""

import numpy as np
from crocoiteeuclasehingeduel16 import expit, fit
from crocoiteeuclasesergefit16 import data, folds, predict, read, spool, store, voile


def main():
    b, *_ = data()
    o = read("data", spool)
    ix = read("grid", voile)["ix"]
    z = read("race", store)
    p = read("bomb", store)
    x = read("field", spool)["base"][ix]
    f = read("field", spool)["now"][ix]
    y = o["win"][ix].astype(float)
    h, j = z["h"], z["j"]
    i = ix[h]
    r = o["r"][ix]
    tap = read("tap", store)
    attempt = tap["dt"] < 9999
    assert y[~attempt].all()
    out = dict(y=y, attempt=attempt)

    def add(a):
        return np.bincount(h, a, minlength=len(r))

    assert np.array_equal(add(z["y"][:, 2]), attempt)
    for k, tr, te in folds(b, o["src"][ix]):
        for tag, base in [("base", x), ("active", f)]:
            out[k + tag] = predict(base, y, r, tr, te, r >= 0, 10)
            q = predict(base, attempt, r, tr, te, r >= 0, 10)
            out[k + tag + "tap"] = q
            conversion = predict(base, 1 - y, r, tr, te, attempt, 10)
            out[k + tag + "chain"] = 1 - q * conversion
            for option in ["moving", "current", "currenthold", "oldhold", "swaphold"]:
                prob = z[k + option][:, 2]
                out[k + tag + option] = 1 - add(prob) * conversion
        mask = z["y"][:, 2]
        w = tr[:, h[mask]] / np.bincount(r[attempt])[r[h[mask]]]
        w *= 500 / w.sum(1, keepdims=True)
        for name in ["current", "old", "swap"]:
            aims = p[name]
            design = np.c_[
                x[h],
                o["kit"][i, j],
                o["x"][i, -1, j, 0] / 100,
                np.exp(-o["path"][i, -1, j] / 500),
                aims[h, :, j].max(1),
                aims[h, :, :5].max((1, 2)),
            ]
            coef = fit(design[mask], 1 - y[h[mask]], w, 20)[te[h]]
            chance = expit(coef[:, 0] + (coef[:, 1:] * design).sum(1))
            prob = z[k + "currenthold"][:, 2]
            out[k + name + "convert"] = 1 - add(chance * prob)
            out[k + name + "full"] = 1 - out[k + "basetap"] * add(chance * prob) / add(prob)
        print(k, flush=True)
    np.savez(store("finish"), **out)


if __name__ == "__main__":
    main()
