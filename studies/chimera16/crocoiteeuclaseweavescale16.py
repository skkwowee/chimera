"""Sensitivity of an additive teammate adjustment to scale and single-series deletion."""

import numpy as np
import pandas as pd
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasevanesector16 import OUT, data, read
from crocoiteeuclaseweftinfluence16 import forecasts


def store(k):
    return OUT / ("crocoiteeuclaseweave" + k + "-local.npz")


def main():
    b, d, src, n, f, a, count, route = data()
    rows = []

    q = read("return", store)
    r = n["r"]
    y = b["win"][src]
    ids, rev, num = np.unique(r, return_inverse=True, return_counts=True)
    s, group = np.unique(d.series.to_numpy()[ids], return_inverse=True)
    for k, _, warp in forecasts(b, src):
        err = {"warp": ((warp - y) ** 2)[:, None]}
        for tag in ["space", "now", "wrong", "fixed", "damage"]:
            delta = q[k + tag + "win"] - q[k + "pairwin"]
            for name, scale in [("half", 0.5), ("unit", 1), ("double", 2)]:
                p = (warp + scale * delta).clip(0, 1)
                err[tag + name] = ((p - y) ** 2)[:, None]
        tests = [(tag, "warp") for tag in err if tag != "warp"] + [
            ("nowunit", tag + "unit") for tag in ["wrong", "fixed", "space", "damage"]
        ]
        before = len(rows)
        compare(rows, d, r, np.ones(len(r), bool), 0, "all", k[:-1], err, tests, ["win"])
        for item, (one, two) in zip(rows[before:], tests, strict=True):
            change = np.bincount(rev, weights=(err[one] - err[two])[:, 0]) / num
            drop = (change.sum() - np.bincount(group, weights=change)) / (len(ids) - np.bincount(group))
            item.update(drop_min=drop.min(), drop_max=drop.max(), improved=(change < 0).sum(), worse=(change > 0).sum())
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseweavescale.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
