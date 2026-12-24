"""Score directed attribution separately from timing and side."""

import numpy as np
import pandas as pd
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasevoilefit16 import data, folds, read, spool, store
from crocoiteeuclasevoilefuture16 import OUT


def group(g, q):
    side = np.zeros((len(g["ix"]), 2, q.shape[1]))
    np.add.at(side, (g["h"], g["a"] // 5), q)
    return side


def loss(g, diff):
    side = group(g, diff)
    timing = side.sum(1) ** 2
    edges = group(g, diff**2).sum(1)
    return np.c_[timing, side.sum(1) ** 2 + (side**2).sum(1), edges + timing]


def main():
    b, d, *_ = data()
    o = read("data", spool)
    g = read("grid", store)
    z = read("race", store)
    ix = g["ix"]
    rows = []
    names = [s + "_" + k for s in ["timing", "side", "edge"] for k in ["aim", "hit", "kill"]]
    for k, _, _ in folds(b, o["src"]):
        vals = {name[len(k) :]: loss(g, q - z["y"]) for name, q in z.items() if name.startswith(k)}
        tests = (
            [("motion", "base")]
            + [("now", tag) for tag in ["motion", "swap", "old", "pre"]]
            + [(tag, "now") for tag in ["nowcue", "damage", "nowhelp"]]
            + [("nowcue", "swapcue"), ("nowhelp", "swaphelp")]
        )
        for scope, mask in [("all", ix >= 0), ("multiple", o["live"][ix].reshape(-1, 2, 5).sum(2).min(1) > 1)]:
            compare(rows, d, o["r"][ix], mask & o["core"][ix], 0, scope, k[:-1], vals, tests, names)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasevoileduel.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
