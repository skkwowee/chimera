"""Competing first damage sources with an explicit no-unique-source branch."""

import numpy as np
from crocoiteeuclasepoplinray16 import data, read, store, weave
from crocoiteeuclasevoilerace16 import fit, folds


def projections(f):
    ray = read("ray", store)

    def best(q, idx):
        m = np.zeros(len(f["h"]))
        np.maximum.at(m, idx, q)
        return m

    for tag in ["drift", "old", "wrong"]:
        line = ray[tag].astype(float)
        early = line[:, :2].mean(1)
        late = line[:, 2:].mean(1)
        focus = f["focus"]
        yield (
            tag,
            np.c_[
                best(early * focus, f["sender"]),
                best(late * focus, f["sender"]),
                best(late * f["near"], f["sender"]),
                best(late * focus, f["receiver"]),
            ],
        )


def designs(f):
    base = np.c_[f["space"], f["move"]]
    yield "move", base
    for name in ["now", "old", "swap"]:
        yield name, np.c_[base, f[name]]
    now = np.c_[base, f["now"]]
    for key, x in projections(f):
        yield "line" + key, np.c_[now, x]
    for key in ["cue", "fake", "past", "assist"]:
        yield key, np.c_[now, f[key]]


def run(tags, tasks, name):
    b, *_ = data()
    a = read("data", weave)
    f = read("field", store)
    out = {}
    for tag, x in designs(f):
        if tag not in tags:
            continue
        for k, tr, te in folds(b, a["src"]):
            preds = [fit(x, f["y"][:, target], f["h"], a["r"], tr, te, pen=10) for target in tasks]
            out[k + tag] = np.column_stack(preds)
        print(tag, flush=True)
    np.savez(store(name), **out)


if __name__ == "__main__":
    run(["move", "now", "old", "swap", "linedrift", "lineold", "linewrong"], [1], "fit")
