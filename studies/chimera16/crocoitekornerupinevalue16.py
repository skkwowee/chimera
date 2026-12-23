"""Evaluate cover for the first return and subsequent trade."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT, score, units
from crocoitekornerupinechain16 import FILE, development, sample


def models(a, split):
    key = split + "_"
    pp = {k[len(key) :]: a[k].astype(float) for k in a.files if k.startswith(key)}
    for k, p in pp.items():
        pp[k] = p / p.sum((1, 2), keepdims=True).clip(1)
    return pp


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a:
        s = a["s"]
        y = a["y"]
        groups = units(dict(r=z["r"][s]), np.arange(len(s)), dict(all=s >= 0))

        def cost(p):
            e = p.sum(2) - y.sum(2)
            return np.c_[e.sum(1) ** 2, (e**2).sum(1), 1 - y.sum(2)[np.arange(len(y)), p.sum(2).argmax(1)]]

        def branch(p, axis):
            err = (p - y).reshape(-1, 4, 2, 2).sum(axis)
            return np.c_[(err**2).sum(1), err.sum(1) ** 2]

        for split in ("strict", "teams", "maps"):
            pp = models(a, split)
            score(
                rows, d, groups, split, "all", {k: cost(p) for k, p in pp.items()}, ["death", "pair", "miss"], "cover"
            )
            for name, axis, labels in (("safe", 2, ["safe", "traded"]), ("time", 3, ["fast", "slow"])):
                costs = {k: branch(p, axis) for k, p in pp.items() if p.shape[2] == 4}
                e = pp[name] - y.reshape(-1, 4, 2, 2).sum(axis)
                costs[name] = np.c_[(e**2).sum(1), e.sum(1) ** 2]
                score(rows, d, groups, split, name, costs, labels + ["team_" + k for k in labels], "cover")
    pd.DataFrame(rows).to_csv(OUT / "crocoitekornerupinevalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
