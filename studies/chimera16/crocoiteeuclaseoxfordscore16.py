"""Paired tests on the signed kill margin, allocation and actual event direction."""

import numpy as np
import pandas as pd
from crocoiteeuclaseoxfordlink16 import allocate, bundle, forecasts, targets, tests
from crocoiteeuclaseoxfordpool16 import data, folds, pairs, read, weave
from crocoiteeuclasesateentime16 import OUT, compare


def main():
    b, d, src, n, f = data()
    a = read("data", weave)
    pack = bundle()
    i = a["i"]
    e, rev, yes, y = pairs(a)
    j = i[e]
    sign = np.where(a["yes"], np.where(a["actor"] < 5, 1.0, -1.0), 0.0)
    actual = (a["actor"][i] == a["u"]) & (a["victim"][i] == a["v"])
    size = len(src)
    rows = []
    for k, _, _ in folds(b, a["src"]):
        early, late = forecasts(a, k, pack)
        total = np.bincount(i, early + late)
        vals = {}
        for tag, goal in targets(a, k, pack, early, late):
            u, v = allocate(a, early, late, goal)
            q = u + v
            np.testing.assert_allclose(np.bincount(j, q[e] - q[rev]), goal, atol=1e-9)
            np.testing.assert_allclose(np.bincount(i, q), total, atol=1e-9)
            assert q.min() >= -1e-10
            err = (goal - sign) ** 2
            order = np.bincount(i, (q - actual) ** 2) + (total - a["yes"]) ** 2
            cond = ((goal / total - sign) / 2) ** 2
            direction = np.bincount(j, yes * (q[e] / (q[e] + q[rev]) - y) ** 2)
            vals[tag] = np.c_[err, order, cond, direction][:size]
        for name, m in [("all", n["r"] >= 0), ("multi", f["live"].reshape(-1, 2, 5).sum(2).min(1) > 1)]:
            compare(
                rows,
                d,
                n["r"],
                m,
                0,
                name,
                k[:-1],
                {t: v[:, :2] for t, v in vals.items()},
                tests(),
                ["signed", "ordered"],
            )
        compare(
            rows,
            d,
            n["r"],
            a["yes"][:size],
            0,
            "given",
            k[:-1],
            {t: v[:, 2:] for t, v in vals.items()},
            tests(),
            ["side", "direction"],
        )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseoxfordscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
