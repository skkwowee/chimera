"""Does the transfer survive a different penalty for the baseline?"""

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

    raw = read("risk", wane)
    law = read("law", wane)
    price = read("price", wane)
    base = read("matched", wane)
    adj = read("pressure", store)
    curve = read("shrink", store)
    for k, _, _ in folds(b, src):
        delta = (
            (law[k + "cue128"] - law[k + "access128"] + raw[k + "historylaw"] - raw[k + "movelaw"])
            * price[k + "slack128"]
        ).sum(1)
        q = {pen: curve[k + pen] for pen in ["3", "10", "60"]}
        q.update({"30": adj[k + "low"], "100": base[k + "balanced"], "300": adj[k + "high"]})
        vals = {}
        tests = []
        for pen, u in q.items():
            vals[pen] = (((u + delta).clip(0, 1) - y) ** 2)[:, None]
            vals["direct" + pen] = ((u - y) ** 2)[:, None]
            tests.append((pen, "direct" + pen))
            if pen != "100":
                tests.append((pen, "100"))
        for scope, m in masks(n, count).items():
            compare(rows, d, r, m, 0, scope, k[:-1], vals, tests, ["win"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasecleatscale.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
