"""Predict the next shooter directly, before assigning their victim."""

import numpy as np
from crocoiteeuclasecalicofit16 import data, folds, pop, read, store, weave
from crocoiteeuclasedimityvictim16 import features, fit


def main():
    b, *_ = data()
    a = read("data", weave)
    f = read("field", pop)
    y = a["actor"][f["h"]] == f["j"]
    np.testing.assert_array_equal(np.bincount(f["h"], y), a["yes"])
    opts = dict(features(a, f))
    out = {}
    for name in ["joint", "shape", "earlier", "wrong", "cue"]:
        x = opts[name] if name != "cue" else np.c_[opts["joint"], f["cue"], f["past"]]
        for k, tr, te in folds(b, a["src"]):
            out[k + name] = fit(x, y, f["h"], a["r"], tr, te)
        print(name, flush=True)
    np.savez(store("actor"), **out)


if __name__ == "__main__":
    main()
