"""Cadence controls at impact. Restrict to quiet victims without discarding their future outcomes."""

import numpy as np
import pandas as pd
from crocoiteeuclasecleatcount16 import folds
from crocoiteeuclaseflintpose16 import store as flint
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasevanesector16 import OUT, data, read


def store(k):
    return OUT / ("crocoiteeuclasecant" + k + "-local.npz")


def main():
    b, d, src, n, f, a, count, route = data()

    rows = []

    a = read("anchor", flint)
    q = read("reply", flint)
    e = read("events", flint)
    z = read("cadence", store)
    r = n["r"][a["i"]]
    y = dict(
        fire2=z["shot"] <= 2,
        fire8=z["shot"] <= 8,
        damage8=q["returned"] & (q["reverse"] <= 8),
        damage=q["returned"],
        death=q["killed"],
        win=q["win"],
    )
    tags = ["view", "status", "phase", "reverse", "both", "lag", "wrong"]
    current = z["age"] <= 8
    cold = (z["age"] > 16) & (e["reverse"][q["u"]] > a["dt"])
    groups = dict(
        all=r >= 0, quiet=cold, active=current, burst=z["burst"], single=current & ~z["burst"], other=~z["burst"]
    )
    for k, _, _ in folds(b, src):
        vals = {tag: np.column_stack([(z[k + tag + task] - truth) ** 2 for task, truth in y.items()]) for tag in tags}
        tests = [("phase", tag) for tag in tags if tag != "phase"]
        for name, m in groups.items():
            compare(rows, d, r, m, 0, name, k[:-1], vals, tests, list(y))
    for name, m in groups.items():
        repeat = z["age"] + z["shot"] - z["gap"]
        print(
            name,
            m.sum(),
            len(np.unique(r[m])),
            *[int(v[m].sum()) for v in y.values()],
            (m & (abs(repeat) <= 1) & (z["shot"] <= 8) & (z["gap"] <= 8)).sum(),
        )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasecantscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
