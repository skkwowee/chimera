"""Compare route history lengths and timing-only versus role-preserving approaches."""

import numpy as np
import pandas as pd
from crocoiteeuclasecleatcount16 import OUT, data, folds, read, store, wane
from crocoiteeuclasequiverscore16 import compare


def masks(n, count):
    age = n["age"]
    return dict(
        all=age > 0,
        first=age == 32,
        equal=count[:, 0] == count[:, 1],
        multi=count.min(1) > 1,
        early=age <= 320,
        mid=(age > 320) & (age <= 960),
        late=age > 960,
    )


def main():
    b, d, src, n, f, a, count, route = data()
    r = n["r"]
    y = b["win"][src]
    rows = []

    model = read("commit", store)
    risk = read("risk", wane)
    law = read("law", wane)
    price = read("price", wane)
    for k, _, _ in folds(b, src):
        delta = (
            (law[k + "cue128"] - law[k + "access128"] + risk[k + "historylaw"] - risk[k + "movelaw"])
            * price[k + "slack128"]
        ).sum(1)
        target = np.c_[y, a["tap"] <= 320, a["tap"] < 9999]
        err = {}
        for tag in ["route", "context", "pace", "speed", "swap", "move1", "move2", "move4", "move8", "both"]:
            p = model[k + tag]
            err[tag] = np.c_[(p - target) ** 2, ((p[:, 0] + delta).clip(0, 1) - y) ** 2]
        tests = [("move4", tag) for tag in err if tag != "move4"] + [
            ("context", "route"),
            ("pace", "context"),
            ("both", "route"),
        ]
        groups = masks(n, count)
        groups["full"] = n["age"] >= 288
        for scope, m in groups.items():
            compare(rows, d, r, m, 0, scope, k[:-1], err, tests, ["win", "tap", "attempt", "transfer"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasecleatpath.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
