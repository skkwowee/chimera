"""Test supervision from forecast-time duel groups.
Event components are a retrospective diagnostic only."""

import numpy as np
import pandas as pd
from crocoiteeuclasebalancelocal16 import FILE as LOCAL
from crocoiteeuclasebalancescore16 import (
    FILE,
    NAMES,
    OUT,
    SEEDS,
    SIDE,
    development,
    local,
    measures,
    pack,
    sample,
    score,
    units,
)

MODES = ("now", "project", "single", "close", "wrong", "line")


def evaluate(path, modes, label, extra=None):
    rows = []
    z = sample()
    d = development()[0]
    with np.load(FILE) as a, np.load(path) as f:
        q = a["q"]
        meta = dict(r=z["r"][a["s"]])
        plan = units(meta, q, dict(all=q >= 0, active=a["duels"] > 0, crowd=a["size"].max(1) > 2))
        truth = a["actual"]
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            pp = {k: pack(a, a[key + k].mean(0)[:, 0]) for k in ("base", "strong", "both")}
            if extra:
                with np.load(extra) as b:
                    pp["medium"] = pack(a, np.stack([b[key + "medium" + str(seed)] for seed in SEEDS]).mean(0)[:, 0])
            for k in modes:
                pp[k] = pack(a, np.stack([f[key + k + str(seed)] for seed in SEEDS]).mean(0)[:, 0])
            loss = {}
            for k, v in pp.items():
                e = (truth - v) * SIDE
                actual = local(e, a["event"])
                task = measures(truth, v, a["project"], a[key + "combat"], a["win"])
                loss[k] = np.c_[task, actual, task[:, 0] - task[:, 5]]
            score(rows, d, plan, split, "graph", loss, NAMES + ["realized", "outside"], "project")
    pd.DataFrame(rows).to_csv(OUT / ("crocoiteeuclasebalance" + label + ".csv"), index=False, float_format="%.10f")


if __name__ == "__main__":
    evaluate(LOCAL, MODES, "graph")
