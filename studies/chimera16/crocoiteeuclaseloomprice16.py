"""Price trades with a low-dimensional win head, predict them with a richer head."""

import numpy as np
from crocoiteeuclaseloomvalue16 import data, expit, fit, folds, predict, read, store, team


def main():
    b, d, src, n, f, a, count, route = data()
    z = read("anchor", store)
    p = read("pair", store)
    m = read("probe", store)
    q = read("value", store)
    i = z["i"]
    y = q["win"]
    t = q["trade"]
    v = q["repeat"]
    hit = q["damage"]
    x = dict(team(z, p, m, n))["gap"]
    out = {}
    for k, tr, te in folds(b, src):
        mask = tr[:, i]
        fold = te[i]

        def price(design, t=t, v=v, mask=mask, fold=fold):
            w = fit(np.c_[design, t, v], y, mask, 70)[fold]
            off = w[:, 0] + (design * w[:, 1:-2]).sum(1)
            return expit(off[:, None] + w[:, -2:] @ np.array([[0, 1, 0], [0, 0, 1]]))

        val = price(x)
        repeat = predict(x, v, mask & ~t, fold, 70)
        for tag in ["gap", "aim", "path", "wrong", "arc", "cue"]:
            prob = q[k + tag + "trade"]
            out[k + tag] = (1 - prob) * ((1 - repeat) * val[:, 0] + repeat * val[:, 2]) + prob * val[:, 1]
        np.testing.assert_allclose(out[k + "gap"], q[k + "gapmix"])
        for task, target in [("damage", hit), ("trade", t)]:
            w = fit(np.c_[x, target], y, mask, 70)[fold]
            off = w[:, 0] + (x * w[:, 1:-1]).sum(1)
            v0 = expit(off)
            delta = expit(off + w[:, -1]) - v0
            for tag in ["gap", "aim", "wrong", "path", "arc"]:
                out[k + tag + task] = v0 + q[k + tag + task] * delta
        out[k + "direct"] = q[k + "gapwin"]
    np.savez(store("price"), **out)


if __name__ == "__main__":
    main()
