"""Competing returns, death, and survival forecasts at surviving impact ticks."""

import numpy as np
import pandas as pd
from crocoiteeuclasecleatcount16 import folds
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasevanesector16 import OUT, data, read


def store(k):
    return OUT / ("crocoiteeuclaseflint" + k + "-local.npz")


def main():
    b, d, src, n, f, a, count, route = data()
    r = n["r"]
    rows = []

    q = read("reply", store)
    z = read("anchor", store)
    a = read("race", store)
    e = read("events", store)
    i = z["i"]
    u = q["u"]
    y = q["win"]
    outcome = np.c_[~(q["returned"] | q["killed"]), q["returned"], q["killed"]]
    for k, _, _ in folds(b, src):
        err = {}
        for tag in ["base", "view", "team", "swap", "lag"]:
            p = a[k + tag + "law"]
            price = a[k + tag + "price"]
            direct = a[k + tag + "direct"]
            mixture = (p * price).sum(1)
            transfer = a[k + "basedirect"] + ((p - a[k + "baselaw"]) * a[k + "baseprice"]).sum(1)
            err[tag] = np.c_[
                ((p - outcome) ** 2).sum(1),
                (p[:, 1] - outcome[:, 1]) ** 2,
                (p[:, 2] - outcome[:, 2]) ** 2,
                (direct - y) ** 2,
                (mixture - y) ** 2,
                (transfer.clip(0, 1) - y) ** 2,
            ]
        for scope, m in dict(
            all=i >= 0,
            cold=(q["warm"] > 16) & (e["reverse"][u] > z["dt"]),
            alternate=((z["x"][:, -1, :, 0] > 0) & (np.arange(10) // 5 == z["h"][:, None] // 5)).sum(1) > 1,
            delayed=(q["reverse"] > 8) & (q["dead"] > 8) & (e["actor"][u] > z["dt"] + 8),
        ).items():
            compare(
                rows,
                d,
                r[i],
                m,
                0,
                scope,
                k[:-1],
                err,
                [("view", "base"), ("view", "swap"), ("view", "lag"), ("team", "view")],
                ["law", "reply", "death", "direct", "mixture", "transfer"],
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseflintfight.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
