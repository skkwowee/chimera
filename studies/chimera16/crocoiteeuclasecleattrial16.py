"""Only change the direct route baseline. Keep the two tactical adjustments fixed."""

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

    risk = read("risk", wane)
    law = read("law", wane)
    price = read("price", wane)
    model = read("pressure", store)
    base = read("matched", wane)
    for k, _, _ in folds(b, src):
        delta = (
            (law[k + "cue128"] - law[k + "access128"] + risk[k + "historylaw"] - risk[k + "movelaw"])
            * price[k + "slack128"]
        ).sum(1)
        p = {"route": base[k + "balanced"]}
        for tag in ["low", "high", "clock", "contact", "straight", "old", "rotate", "contactLow", "contactHigh"]:
            p[tag] = model[k + tag]
        err = {name: np.c_[(prob - y) ** 2, ((prob + delta).clip(0, 1) - y) ** 2] for name, prob in p.items()}
        tests = (
            [("contact", tag) for tag in p if tag != "contact"]
            + [(tag, "route") for tag in ["low", "high", "clock", "contactLow", "contactHigh"]]
            + [("contactLow", "low"), ("contactHigh", "high")]
        )
        for scope, m in masks(n, count).items():
            compare(rows, d, r, m, 0, scope, k[:-1], err, tests, ["direct", "transfer"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasecleattrial.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
