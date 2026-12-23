"""Transfer held predictions from general inbound fire to support."""

import numpy as np
import pandas as pd
from crocoiteeuclaseclockpool16 import FILE as POOL
from crocoiteeuclaseclockpool16 import MODES
from crocoiteeuclaseclockscore16 import (
    FILE,
    OLD,
    OUT,
    PAIR,
    PAIRS,
    SPLITS,
    base,
    development,
    evaluate,
    groups,
    sample,
    score,
)


def transfer(f, old, p, a, b, split):
    key = split + "_"
    initial = base(f, old, p, a, split)
    pp = {k: initial[k] for k in ("joint", "flat", "subtract", "zero")}
    pp.update({k: b[key + k][:, :, :, 0] for k in MODES})
    pp["raw"] = b[key + "history"][:, :, :, 2]
    pp["mix"] = (pp["joint"] + pp["history"]) / 2
    pp["dilute"] = (pp["history"] + pp["raw"]) / 2
    return pp


def main():
    rows = []
    z = sample()
    d = development()[0]
    with np.load(FILE) as f, np.load(PAIRS) as a, np.load(PAIR) as p, np.load(OLD) as old, np.load(POOL) as b:
        y = f["y"]
        plan = groups(a, z)
        for split in SPLITS:
            pp = transfer(f, old, p, a, b, split)
            evaluate(rows, d, plan, split, pp, y[:, :, :, 0], "history", "transfer")
            small = {"all": plan["all"]}
            evaluate(
                rows,
                d,
                small,
                split,
                {k: pp[k] for k in ("mix", "flat", "joint", "zero", "pool")},
                y[:, :, :, 0],
                "mix",
                "blend",
            )
            remove = {k: b[split + "_" + k][:, :, :, 1].sum((1, 2)) for k in MODES if k != "simple"}
            remove["joint"] = f[split + "_joint"][:, :, :, 1].sum((1, 2))
            remove["previous"] = old[split + "_full"][:, :, 1].sum(1)
            costs = {k: ((v - y[:, :, :, 1].sum((1, 2))) ** 2)[:, None] for k, v in remove.items()}
            score(rows, d, small, split, "removal", costs, ["kill"], "history")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseclockcompare.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
