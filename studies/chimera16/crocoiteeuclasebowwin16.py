"""Separate explicit identity shifts from a refit of the sequence value model."""

import numpy as np
import pandas as pd
from crocoiteeuclasearcroll16 import OUT, losses, score, units
from crocoiteeuclasebowprice16 import SPLITS, load, path, shift, store, truth


def candidates(net, key):
    base = net[key + "base"]
    yield "base", base
    for tag in ("hp", "gear", "armor", "kit", "wrong", "past", "first", "second"):
        exact, uniform, blank, _ = net[key + tag].T
        yield tag, shift(base, exact, uniform, 1)
        yield tag + "_zero", shift(base, exact, blank, 1)
        if tag in ("kit", "hp", "wrong"):
            for weight in (-1, 0.5, 2, 4):
                yield tag + "_" + str(weight), shift(base, exact, uniform, weight)


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    label, t, valid = truth(b)
    with np.load(path("data")) as f:
        keep = f["32_valid"] & valid
    groups = units(dict(r=ids), r, dict(all=keep))
    rows = []
    with np.load(store("price")) as net:
        for split in SPLITS:
            key = split + "_"
            outcome = b["win"]
            vals = {name: losses(outcome, p) for name, p in candidates(net, key)}
            score(rows, d, groups, split, "shift", vals, ["win", "log"], "base")
            actual = net[key + "kit"][:, 3]
            raw = {}
            for name in ("zero", "hp", "gear", "armor", "kit", "wrong", "past", "first", "second"):
                exact, uniform, blank, _ = net[key + name].T
                for suffix, p in (("", exact), ("_flat", uniform)):
                    raw[name + suffix] = np.c_[losses(outcome, p), (p - actual) ** 2]
            score(rows, d, groups, split, "price", raw, ["win", "log", "proxy"], "kit")
            print(split)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasebowwin.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
