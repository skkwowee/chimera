"""Model departure, replacement and post-departure damage without future test features."""

import numpy as np
from crocoiteeuclasecleatcount16 import fit
from crocoiteeuclasevaneguard16 import data, folds, options, predict, read, store
from scipy.special import expit


def main():
    b, d, src, n, f, a, count, route = data()
    s = read("leave", store)
    check = read("verify", store)
    guard = read("guard", store)
    i = s["i"]
    leave = s["leave"] <= 64
    dep = check["at"]
    np.testing.assert_array_equal(dep, np.flatnonzero(leave))
    held = s["held"][dep]
    fresh = s["fresh"][dep]
    out = {}
    for name, x in options(n, f, s, a, count).items():
        if name not in ("team", "full"):
            continue
        for k, tr, te in folds(b, src):
            start = guard[k + name + "depart"]
            cond = predict(x[dep], held, tr[:, i[dep]], te[i[dep]], 150)
            w = fit(x[dep], held, tr[:, i[dep]], 150)[te[i]]
            keep = expit(w[:, 0] + (w[:, 1:] * x).sum(1))
            np.testing.assert_allclose(keep[dep], cond)
            w = fit(x[dep[held]], fresh[held], tr[:, i[dep[held]]], 150)[te[i]]
            enter = expit(w[:, 0] + (w[:, 1:] * x).sum(1))
            mix = np.c_[1 - keep, keep * (1 - enter), keep * enter]
            out[k + name + "law"] = start[:, None] * mix
            for task in ["support", "hurt", "danger"]:
                target = check[task] <= 128
                y = np.zeros(len(i), bool)
                y[dep] = target
                out[task] = y
                tag = k + name + task
                out[tag + "direct"] = predict(x, y, tr[:, i], te[i], 200)
                u = np.c_[x[dep], held, fresh]
                w = fit(u, target, tr[:, i[dep]], 150)[te[i]]
                off = w[:, 0] + (x * w[:, 1:-2]).sum(1)
                p = expit(off[:, None] + w[:, -2:] @ np.array([[0, 1, 1], [0, 0, 1]]))
                out[tag + "mix"] = start * (mix * p).sum(1)
                out[tag + "only"] = start * p[:, 0]
        print(name)
    np.savez(store("chain"), **out)


if __name__ == "__main__":
    main()
