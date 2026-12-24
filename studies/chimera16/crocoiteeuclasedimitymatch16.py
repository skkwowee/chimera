"""Project with both moving versus equal-width combinations of one-ended probes."""

import numpy as np
from crocoiteeuclasedimitycache16 import data
from crocoiteeuclasedimityvictim16 import features, fit, folds, pop, read, store, weave


def inputs(a, f):
    baseline = dict(features(a, f))
    paths = read("sweep", store)

    def best(w, idx):
        out = np.zeros(len(f["h"]))
        np.maximum.at(out, idx, w)
        return out

    def project(line):
        early = line[:, :2].mean(1)
        late = line[:, 2:].mean(1)
        focus = f["focus"]
        return np.c_[
            best(early * focus, f["sender"]),
            best(late * focus, f["sender"]),
            best(late * f["near"], f["sender"]),
            best(late * focus, f["receiver"]),
        ]

    x = baseline["shape"]
    s, t = paths["source"].astype(float), paths["target"].astype(float)
    d = paths["drift"].astype(float)
    wall = a["wall0"][a["i"], a["u"], a["v"]][:, None].astype(float)
    np.testing.assert_allclose(project(d), baseline["joint"][:, -4:])
    marginal = s + t - wall
    yield "mean", np.c_[x, project((s + t) / 2)]
    yield "union", np.c_[x, project(marginal.clip(0, 1))]
    yield "residual", np.c_[x, project(marginal.clip(0, 1)), project(d)]
    yield "paired", np.c_[x, project(s), project(t)]
    yield "full", np.c_[x, project(s), project(t), project(d)]


def main():
    b, *_ = data()
    a = read("data", weave)
    f = read("field", pop)
    out = {}
    for name, x in inputs(a, f):
        for k, tr, te in folds(b, a["src"]):
            out[k + name] = fit(x, f["y"][:, 3], f["h"], a["r"], tr, te)
        print(name, flush=True)
    np.savez(store("match"), **out)


if __name__ == "__main__":
    main()
