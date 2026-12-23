"""Prospective scoring for two consecutive gun deaths after the landmark.
A trade targets the most recent killer. A streak credits that killer again."""

import numpy as np
import pandas as pd
from crocoiteeuclaseflankscore16 import units
from crocoiteeuclaseindigocal16 import order
from crocoiteeuclaseindigoscore16 import OUT, PATH, SPLITS, load, score


def labels(b, z):
    i, gun, times, valid, tie = order(b)
    trade = valid & (i[:, 1] == gun[:, 0])
    streak = valid & (gun[:, 1] == gun[:, 0])
    assert not (trade & streak).any()
    s = b["s"]
    ids, r = np.unique(z["r"][s], return_inverse=True)
    plan = units(dict(r=ids), r, dict(all=~tie, second=valid))
    return trade, streak, times, plan, tie


def main():
    rows = []
    b, z, d, _ = load()
    trade, streak, times, plan, tie = labels(b, z)
    with np.load(PATH) as f:
        for split in SPLITS:
            key = split + "_"
            costs = {}
            for k in f:
                if not k.startswith(key):
                    continue
                p, q, total = f[k][:, 31:34].T
                costs[k[len(key) :]] = np.c_[
                    (p - trade) ** 2,
                    (q - streak) ** 2,
                    (p / total.clip(1e-10) - trade) ** 2,
                    (q / total.clip(1e-10) - streak) ** 2,
                ]
            for ref in ("global", "role"):
                score(
                    rows,
                    d,
                    {"all": plan["all"]},
                    split,
                    "prospective",
                    {k: v[:, :2] for k, v in costs.items()},
                    ["trade", "streak"],
                    ref,
                )
                score(
                    rows,
                    d,
                    {"second": plan["second"]},
                    split,
                    "conditional",
                    {k: v[:, 2:] for k, v in costs.items()},
                    ["trade", "streak"],
                    ref,
                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseindigolinks.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
