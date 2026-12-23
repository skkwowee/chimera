"""Score a common winner-price function on every count outcome."""

import numpy as np
import pandas as pd
from crocoiteeuclaseopalall16 import FILE as PARAM
from crocoiteeuclaseopallaw16 import FILE, MODES, OUT, SIDE, SPLITS
from crocoiteeuclaseopalscore16 import CHAIN, NET, PRICE, labels, load, losses, score, solve, targets


def evaluate(model, file, refs, title):
    rows = []
    b, z, d, plan = load()
    death, pmf, *_ = targets(b)
    trade, streak, times, groups, tie = labels(b, z)
    with np.load(file) as a, np.load(PRICE) as f, np.load(NET) as r, np.load(CHAIN) as c, np.load(PARAM) as q:
        for split in SPLITS:
            key = split + "_"
            values = {}
            events = {}
            for mode in [*model, "roster"]:
                if mode == "roster":
                    ref = r[key + "one"]
                    rate = solve(r[key + "one_rate"])[:, -1]
                    v = np.c_[ref[:, :21], ref[:, 39:], rate[:, :2]]
                else:
                    v = a[key + mode]
                price = (v[:, 21:57] * f[key + "volume_price"]).sum(1)
                delta = v[:, :10] - death
                values[mode] = np.c_[
                    losses(b["win"], price), ((v[:, 10:21] - pmf) ** 2).sum(1), (delta**2).sum(1), (delta @ SIDE) ** 2
                ]
                events[mode] = np.c_[losses(trade.astype(float), v[:, 57]), (v[:, 58] - streak) ** 2]
                if file == FILE and mode != "roster":
                    print(split, mode, v[~tie, 57].sum(), q[key + mode][:, 50].mean())
            events["chain"] = np.c_[losses(trade.astype(float), c[key + "shared"]), np.zeros(len(trade))]
            for refname in refs:
                score(
                    rows,
                    d,
                    {"all": plan["all"]},
                    split,
                    "forecast",
                    values,
                    ["win", "nll", "pmf", "dead", "swing"],
                    refname,
                )
                score(
                    rows,
                    d,
                    {"untied": groups["all"]},
                    split,
                    "events",
                    {k: v for k, v in events.items() if k != "chain"},
                    ["trade", "log", "streak"],
                    refname,
                )
            score(
                rows,
                d,
                {"untied": groups["all"]},
                split,
                "ordered",
                {k: v[:, :2] for k, v in events.items()},
                ["trade", "log"],
                "chain",
            )
    pd.DataFrame(rows).to_csv(OUT / ("crocoiteeuclaseopal" + title + ".csv"), index=False, float_format="%.10f")


if __name__ == "__main__":
    evaluate(MODES, FILE, ["roster", "fixed", "swing"], "price")
