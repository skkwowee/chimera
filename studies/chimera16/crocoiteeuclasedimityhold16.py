"""Contrast one-ended projections and fixed-gaze alignment with the two-ended projection."""

import numpy as np
from crocoiteeuclasedimitycache16 import data
from crocoiteeuclasedimityvictim16 import features, fit, folds, pop, read, store, weave


def inputs(a, f):
    baseline = dict(features(a, f))
    paths = read("sweep", store)
    np.testing.assert_array_equal(paths["drift"], read("ray", pop)["drift"])

    def best(w, idx):
        out = np.zeros(len(f["h"]))
        np.maximum.at(out, idx, w)
        return out

    def project(tag, mode):
        line = paths[tag]
        focus = f["focus"][:, None]
        if mode != "static":
            focus = np.exp(-paths[mode + "angle"] / 15) * f["avail"][f["sender"], None]
        aligned = line * focus
        early = aligned[:, :2].mean(1)
        late = aligned[:, 2:].mean(1)
        return np.c_[
            best(early, f["sender"]),
            best(late, f["sender"]),
            best(late * f["near"], f["sender"]),
            best(late, f["receiver"]),
        ]

    x = baseline["shape"]
    drift = baseline["joint"]
    source = project("source", "static")
    target = project("target", "static")
    yield "source", np.c_[x, source]
    yield "target", np.c_[x, target]
    yield "apart", np.c_[x, source, target]
    yield "held", np.c_[drift, project("drift", "drift")]
    yield "back", np.c_[drift, project("drift", "back")]
    yield "fixed", np.c_[drift, project("drift", "static")]
    yield "cross", np.c_[drift, project("source", "source"), project("target", "target")]


def main():
    b, *_ = data()
    a = read("data", weave)
    f = read("field", pop)
    out = {}
    for name, x in inputs(a, f):
        for k, tr, te in folds(b, a["src"]):
            out[k + name] = fit(x, f["y"][:, 3], f["h"], a["r"], tr, te)
        print(name, flush=True)
    np.savez(store("hold"), **out)


if __name__ == "__main__":
    main()
