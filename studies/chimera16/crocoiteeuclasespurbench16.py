"""Regularization and exposure controls for sparse return events."""

import numpy as np
from crocoiteeuclaserelaycontrol16 import enhance
from crocoiteeuclaserelayexchange16 import designs
from crocoiteeuclaserelayweight16 import SPLITS, panel, predict
from crocoiteeuclasespurfield16 import relay, store


def read(tag, fn=store):
    with np.load(fn(tag)) as a:
        return dict(a)


def main():
    b, z, d, q, base, keep, site, plant = panel()
    n = read("grid", relay)
    f = read("roster", relay)
    src = q[n["i"]]

    counts = f["live"].reshape(-1, 2, 5).sum(2)
    a = read("data")
    valid = a["state"] < 5

    trade = a["trade"] > 0

    cue = dict(designs(read("pair", relay), n, f))["cue"]
    h = enhance(n, f)
    x = np.c_[cue, h]
    both = counts.min(1) > 1
    support = (counts - 1).clip(0)
    rich = np.c_[x, both, support, support.prod(1), np.log(counts).sum(1)]
    out = {}
    for name, features, pen in [
        ("weak", x, 30),
        ("ridge", x, 500),
        ("strong", x, 2000),
        ("live", rich, 500),
        ("compact", np.c_[counts, h, both], 100),
    ]:
        for split in SPLITS:
            k = split + "_"
            tr = b[k + "tr"][:, src] & valid
            te = b[k + "te"][:, src].argmax(0)
            out[k + name] = predict(features, trade, tr, te, pen) * (counts.max(1) > 1)
        print(name)
    np.savez(store("bench"), **out)


if __name__ == "__main__":
    main()
