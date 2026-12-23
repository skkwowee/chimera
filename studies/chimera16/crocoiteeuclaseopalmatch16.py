"""Reprice reweighted full trajectories using frozen count prices."""

import numpy as np
import pandas as pd
from crocoiteeuclasemicanet16 import SIDE
from crocoiteeuclaseopalscore16 import PRICE, labels, load, losses, score, targets
from crocoiteeuclaseopaltags16 import FILE, OUT, SPLITS


def main():
    b, z, d, plan = load()
    death, pmf, *_ = targets(b)
    trade, _, _, groups, _ = labels(b, z)
    rows = []
    with np.load(FILE) as a, np.load(PRICE) as f:
        for split in SPLITS:
            key = split + "_"
            values = {}
            events = {}
            for mode in ["raw", "free", "active", "two"]:
                x = a[key + mode]
                price = (x[:, :36] * f[key + "volume_price"]).sum(1)
                delta = x[:, 36:] - death
                values[mode] = np.c_[losses(b["win"], price), (delta**2).sum(1), (delta @ SIDE) ** 2]
                events[mode] = losses(trade.astype(float), a[key + mode + "_trade"])
            score(rows, d, {"all": plan["all"]}, split, "forecast", values, ["win", "nll", "dead", "swing"], "raw")
            score(rows, d, {"untied": groups["all"]}, split, "events", events, ["trade", "log"], "raw")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseopalmatch.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
