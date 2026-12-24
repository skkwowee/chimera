"""Measure the incremental value of predicted attack windows for blocked engagements."""

import numpy as np
import pandas as pd
from crocoiteeuclasecleatcount16 import folds
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasevanesector16 import OUT, data, read, store


def main():
    b, d, src, n, f, a, count, route = data()
    r = n["r"]
    rows = []

    s = read("leave", store)
    line = read("line", store)
    conv = read("convert", store)
    ix = line["ix"]
    i = s["i"][ix]
    j = s["j"][ix]
    h = s["h"][ix]
    step = n["cue"].any(1)[i, h, 1]
    shot = n["cue"].any(1)[i, h, 0]
    reveal = read("reveal", store)
    scopes = dict(all=i >= 0, hidden=~reveal["clear-16"][i, j, h], shot=shot, steps=step & ~shot, prior=s["prior"][ix])
    for k, _, _ in folds(b, src):
        err = {}
        for tag in ["motion", "past", "real", "wrong"]:
            err[tag] = np.column_stack(
                [
                    (line[k + tag + name] - (line[name][ix] <= (128 if name == "hit" else 64))) ** 2
                    for name in ["line", "own", "both", "hit"]
                ]
            )
        target = line["hit"][ix] <= 128
        vals = {
            tag: ((conv[k + tag] - target) ** 2)[:, None]
            for tag in ["ownreal", "ownwrong", "ownpast", "linereal", "bothreal", "30", "150", "500"]
        }
        vals["direct"] = err["real"][:, 3:]
        for scope, m in scopes.items():
            compare(
                rows,
                d,
                r[i],
                m,
                0,
                scope,
                k[:-1],
                err,
                [("past", "motion"), ("real", "past"), ("real", "wrong")],
                ["line", "own", "both", "hit"],
            )
            compare(
                rows,
                d,
                r[i],
                m,
                0,
                scope,
                k[:-1],
                vals,
                [("ownreal", tag) for tag in vals if tag != "ownreal"],
                ["transfer"],
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasevanecombat.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
