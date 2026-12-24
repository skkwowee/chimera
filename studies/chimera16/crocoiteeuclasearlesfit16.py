"""Keep the lateral model's parameter count and seed while adding forward-diagonal openings."""

import numpy as np
from crocoiteeuclasenimesnet16 import data, features, fit, folds, pairs, read, store, weave


def path(k):
    return store(k).with_name("crocoiteeuclasearles" + k + "-local.npz")


def design():
    b, *_ = data()
    a = read("data", weave)
    z = features(a)
    p = read("diagonal", store)
    line = p["line"]
    diag = np.c_[line.mean((1, 2)), (p["free"] & ~line).mean((1, 2))]
    e, rev, *_ = pairs(a)
    other = np.empty_like(a["i"])
    other[e], other[rev] = rev, e
    wide = np.c_[diag, diag[other]]
    return b, a, z, wide


def main():
    b, a, z, wide = design()
    out = {}
    for tag, motion, sweep in [
        ("diagonal", "motion", wide),
        ("lag", "lag", z["corner"]),
        ("both", "lag", wide),
        ("wrong", "wrong", wide),
    ]:
        x = np.c_[z["state"], z["history"], z[motion], sweep]
        for k, tr, te in folds(b, a["src"]):
            out[k + tag] = np.mean([fit(a, x, tr, te, s, [50])[50] for s in (29, 190, 464)], 0)
        print(tag, flush=True)
    np.savez(path("fit"), **out)


if __name__ == "__main__":
    main()
