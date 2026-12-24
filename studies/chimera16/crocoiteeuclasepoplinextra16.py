"""Matched earlier motion, reversed direction, cue and HP-history controls."""

import numpy as np
from crocoiteeuclasepoplinfit16 import data, designs, fit, folds, read, store, weave


def fields(f):
    opts = dict(designs(f))
    for name in ["cue", "fake", "past", "assist"]:
        yield name, opts[name]

    def best(q, idx):
        m = np.zeros(len(f["h"]))
        np.maximum.at(m, idx, q)
        return m

    for tag, line in read("lag", store).items():
        early = line[:, :2].mean(1)
        late = line[:, 2:].mean(1)
        focus = f["focus"]
        yield (
            tag,
            np.c_[
                opts["now"],
                best(early * focus, f["sender"]),
                best(late * focus, f["sender"]),
                best(late * f["near"], f["sender"]),
                best(late * focus, f["receiver"]),
            ],
        )


def main():
    b, *_ = data()
    a = read("data", weave)
    f = read("field", store)
    out = {}
    for tag, x in fields(f):
        for k, tr, te in folds(b, a["src"]):
            out[k + tag] = fit(x, f["y"][:, 1], f["h"], a["r"], tr, te)
        print(tag, flush=True)
    np.savez(store("extra"), **out)


if __name__ == "__main__":
    main()
