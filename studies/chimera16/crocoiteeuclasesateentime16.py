"""Timing, unordered contact, ordered duel and winner-side decomposition."""

import numpy as np
import pandas as pd
from crocoiteeuclasecalicoblend16 import OUT, compare
from crocoiteeuclasecalicofight16 import pairs
from crocoiteeuclasesateenstage16 import calico, data, folds, read, store, weave


def losses(q, e, rev, i, y):
    error = q - y
    left, right = error[e], error[rev]

    def agg(x):
        return np.bincount(i[e], x)

    event = agg(left + right) ** 2
    return np.c_[
        event,
        event + agg(left) ** 2 + agg(right) ** 2,
        event + agg((left + right) ** 2),
        event + agg(left**2 + right**2),
    ]


def main():
    b, d, src, n, f = data()
    stage = read("stage", store)
    single = read("direct", calico)
    a = read("data", weave)
    e, rev, _, _ = pairs(a)
    i = a["i"]
    y = (a["actor"][i] == a["u"]) & (a["victim"][i] == a["v"])
    rows = []
    for k, _, _ in folds(b, src):
        early = stage[k + "motionearly"]
        late = stage[k + "motionlate"]
        direct = stage[k + "motiondirect"]
        for name, models, target, tests in [
            (
                "late",
                dict(
                    stage=late,
                    direct=direct,
                    mass=direct * (np.bincount(i, late) / np.bincount(i, direct))[i],
                    share=late * (np.bincount(i, direct) / np.bincount(i, late))[i],
                ),
                y & (a["dt"][i] > 32),
                [("stage", "direct"), ("mass", "direct"), ("share", "direct")],
            ),
            ("any", dict(stage=early + late, direct=single[k + "motion"]), y, [("stage", "direct")]),
        ]:
            vals = {tag: losses(q, e, rev, i, target)[: len(src)] for tag, q in models.items()}
            for scope, mask in [("all", n["r"] >= 0), ("multiple", f["live"].reshape(-1, 2, 5).sum(2).min(1) > 1)]:
                compare(rows, d, n["r"], mask, 0, name + scope, k[:-1], vals, tests, ["time", "side", "pair", "order"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasesateentime.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
