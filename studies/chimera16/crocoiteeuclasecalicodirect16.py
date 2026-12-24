"""Single competing pair model, trained on the same first-death event as the actor model."""

import numpy as np
from crocoiteeuclasecalicofit16 import data, folds, pop, read, store, weave
from crocoiteeuclasedimitysupport16 import fit


def inputs(a, f):
    i, u, v = a["i"], a["u"], a["v"]
    s, t = f["sender"], f["receiver"]
    rev = np.full((len(a["r"]), 10, 10), -1)
    rev[i, u, v] = np.arange(len(i))
    other = rev[i, v, u]
    focus = f["focus"]
    state = np.c_[
        f["space"][s, :7],
        f["space"][t, 4:7],
        f["move"][s, 0],
        f["move"][t, 0],
        f["near"],
        focus,
        f["clear"],
        focus * f["clear"],
        focus[other],
        f["clear"][other],
    ]
    yield "now", state
    line = read("ray", pop)["drift"]
    yield (
        "motion",
        np.c_[state, line[:, :2].mean(1), line[:, 2:].mean(1), line.mean(1) * focus, line.mean(1) * f["near"]],
    )


def main():
    b, *_ = data()
    a = read("data", weave)
    f = read("field", pop)
    i = a["i"]
    y = (a["actor"][i] == a["u"]) & (a["victim"][i] == a["v"])
    np.testing.assert_array_equal(np.bincount(i, y), a["yes"])
    order = np.argsort(i, kind="stable")
    out = {}
    for tag, x in inputs(a, f):
        for k, tr, te in folds(b, a["src"]):
            out[k + tag] = fit(x[order], y[order], i[order], a["r"], tr, te)[np.argsort(order)]
            print(tag, k, flush=True)
    np.savez(store("direct"), **out)


if __name__ == "__main__":
    main()
