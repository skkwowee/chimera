"""Within-kill comparisons of distinct candidates, plus descriptive victory residuals."""

import numpy as np
import pandas as pd
from crocoiteeuclasecleatcount16 import folds
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasevanesector16 import OUT, data, read


def store(k):
    return OUT / ("crocoiteeuclaseloom" + k + "-local.npz")


def main():
    b, d, src, n, f, a, count, route = data()
    r = n["r"]
    rows = []

    p = read("pair", store)
    z = read("anchor", store)
    q = read("value", store)
    u = p["u"]
    aim = p["aim"][:, 0] <= 10
    near = p["spacing"] < 400
    g, h = np.where((u[:, None] == u) & aim[:, None] & ~aim)
    for scope, m in dict(
        all=g >= 0,
        ray=p["clear"][g] == p["clear"][h],
        matched=(p["clear"][g] == p["clear"][h]) & (near[g] == near[h]),
        far=p["spacing"][g] > p["spacing"][h],
    ).items():
        y = np.c_[p["hurt"] <= 64, p["trade"] <= 128, p["loss"] <= 128].astype(float)
        compare(
            rows,
            d,
            p["r"][g],
            m,
            0,
            scope,
            "descriptive",
            dict(aligned=y[g], off=y[h]),
            [("aligned", "off")],
            ["hurt", "trade", "lost"],
        )
    for k, _, _ in folds(b, src):
        y = q["win"][:, None]
        base = q[k + "gapwin"][:, None]
        for scope, m in dict(trade=q["trade"], repeat=q["repeat"], neither=~(q["trade"] | q["repeat"])).items():
            compare(
                rows,
                d,
                r[z["i"]],
                m,
                0,
                scope,
                k[:-1],
                dict(observed=y, expected=base),
                [("observed", "expected")],
                ["victory_rate"],
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseloommatched.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
