"""Separate support from the individual sight-by-range interaction."""

import numpy as np
from crocoiteeuclaselumenfield16 import rotate
from crocoiteeuclasepoplinfit16 import data, designs, fit, folds, read, store, weave
from crocoiteeuclasesergegrid16 import heddle


def options(a, f):
    base = dict(designs(f))
    support = f["assist"][:, :2]
    near = f["assist"][:, 2:]
    p = base["linedrift"]
    yield "range", np.c_[base["now"], near]
    yield "group", np.c_[base["now"], support]
    yield "rayrange", np.c_[p, near]
    yield "both", np.c_[p, near, support]
    live = read("grid", heddle)["live"]
    alt = rotate(live)
    h, j = f["h"], f["j"]
    idx = np.full(live.shape, -1)
    idx[h, j] = np.arange(len(h))
    yield "wrong", np.c_[p, near, support[idx[h, alt[h, j]]]]
    yield "all", np.c_[p, near, support, f["cue"], f["past"]]


def main():
    b, *_ = data()
    a = read("data", weave)
    f = read("field", store)
    out = {}
    for tag, x in options(a, f):
        for k, tr, te in folds(b, a["src"]):
            out[k + tag] = fit(x, f["y"][:, 1], f["h"], a["r"], tr, te)
        print(tag, flush=True)
    np.savez(store("cover"), **out)


if __name__ == "__main__":
    main()
