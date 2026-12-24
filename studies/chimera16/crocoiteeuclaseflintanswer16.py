"""Evaluate responses on unique surviving damage anchors, including delayed contests."""

import numpy as np
import pandas as pd
from crocoiteeuclasecleatcount16 import folds
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasevanesector16 import OUT, data, read


def store(k):
    return OUT / ("crocoiteeuclaseflint" + k + "-local.npz")


def main():
    b, d, src, n, f, a, count, route = data()

    rows = []

    q = read("reply", store)
    e = read("events", store)
    s = read("pose", store)
    u = q["u"]
    rid = s["r"][u]
    dt = e["hit"][u]
    cool = (q["warm"] > 16) & (e["reverse"][u] > dt)
    alive = (q["dead"] > 8) & (q["reverse"] > 8) & (e["actor"][u] > dt + 8)
    for k, _, _ in folds(b, src):
        names = ["base", "prior", "pre", "impact", "lag", "path"]
        tasks = ["returned", "killed", "shot", "win"]
        err = {name: np.column_stack([(q[k + name + t] - q[t]) ** 2 for t in tasks]) for name in names}
        tests = [
            ("impact", "base"),
            ("prior", "base"),
            ("impact", "prior"),
            ("impact", "pre"),
            ("impact", "lag"),
            ("path", "impact"),
        ]
        for scope, mask in dict(
            all=u >= 0, cool=cool, late=alive, full=dt >= 16, unanswered=e["reverse"][u] > dt
        ).items():
            compare(rows, d, rid, mask, 0, scope, k[:-1], err, tests, tasks)
    print(
        len(u),
        len(np.unique(rid)),
        np.sum(q["returned"]),
        np.sum(q["killed"]),
        ((q["reverse"] == q["dead"]) & (q["dead"] <= 64)).sum(),
        (q["returned"] & (q["reverse"] <= 8)).sum(),
        cool.sum(),
        alive.sum(),
    )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseflintanswer.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
