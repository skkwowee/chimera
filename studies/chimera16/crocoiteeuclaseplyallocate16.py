"""Allocate one-to-eight-second risk over possible pairs with directed routes and approach aim."""

import numpy as np
from crocoiteeuclasefilamentpair16 import features
from crocoiteeuclasehankdistill16 import data, folds, labels, read, weave
from crocoiteeuclasehankpair16 import allocate
from crocoiteeuclaseplywall16 import store


def choices(h, z, a, ix):
    rev = a["rev"][ix]
    base = next(x[ix] for tag, x in features(h, z) if tag == "now")

    def pair(x):
        return np.c_[x[ix], x[rev]]

    route = pair(a["route"])
    x = np.c_[base, route]
    yield "route", x
    yield "closing", np.c_[x, pair(a["prior"])]
    for tag in ["now", "wrong", "old"]:
        yield tag, np.c_[x, pair(a[tag] * a["blocked"][:, None])]
    yield "flags", np.c_[x, pair(a["candidate"] * a["blocked"][:, None])]
    yield "both", np.c_[x, pair(a["now"])]
    cue = z["sound"][:, 2:4].any(1)
    other = z["other"][:, 2:4].any(1)
    shift = (a["now"] - a["old"]).clip(0).max(1)
    yield "cue", np.c_[x, pair(a["now"]), pair(cue * shift)]
    yield "fake", np.c_[x, pair(a["now"]), pair(other * shift)]


def main():
    b, *_ = data()
    h = read("data", weave)
    z = read("features", weave)
    n = int(h["size"])
    ix = np.flatnonzero(h["u"] < 5)
    i, u, v = [h[key][ix] for key in ["i", "u", "v"]]
    yes, _, a, j = labels(h)
    y = yes[i] & (((a[i] == u) & (j[i] == v)) | ((a[i] == v) & (j[i] == u)))
    np.testing.assert_array_equal(np.bincount(i, weights=y), yes)
    late = y & (h["dt"][i] >= 64)
    out = dict(i=i[i < n], u=u[i < n], v=v[i < n], y=late[i < n])
    a0 = read("aim", store)
    for tag, x in choices(h, z, a0, ix):
        for k, tr, te in folds(b, h["src"]):
            out[k + tag] = allocate(x, late, i, h["r"], tr, te, n)
        print(tag, flush=True)
    np.savez(store("allocate"), **out)


if __name__ == "__main__":
    main()
