"""Fixed winner translations, calibration and concentration of errors by player.
A reconciliation preserving the swing gives the same winner forecast."""

import numpy as np
import pandas as pd
from crocoiteeuclasebalancereconcile16 import (
    FILE,
    FIX,
    OUT,
    SIDE,
    combine,
    development,
    predictions,
    sample,
    score,
    units,
)
from scipy.special import expit


def main():
    rows = []
    z = sample()
    d = development()[0]
    with np.load(FILE) as a, np.load(FIX) as f:
        q = a["q"]
        meta = dict(r=z["r"][a["s"]])
        plan = units(meta, q, dict(all=q >= 0, first=a["j"] == 0, active=a["duels"] > 0))
        truth = a["actual"]
        hp = a["hp"]
        win = a["win"]
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            raw = predictions(a, f, key)
            pp = combine(hp, raw)
            base = a[key + "combat"]
            weights = {"zero": np.zeros_like(base)}
            costs = {}
            for mode, v in pp.items():
                diff = -v @ SIDE
                if mode in raw:
                    weights[mode] = diff
                if mode == "medium":
                    weights.update(half=0.5 * diff, reverse=-diff, large=1.5 * diff)
                err = (truth - v) ** 2
                top = v.argmax(1)
                r = np.arange(len(top))
                costs[mode] = np.c_[err.max(1), truth.max(1) - truth[r, top], err.sum(1), np.abs(truth - v).sum(1)]
            score(rows, d, plan, split, "player", costs, ["max_error", "missed_hp", "actor", "absolute"], "base")
            prices = {
                k: np.c_[(expit(base + v) - win) ** 2, np.logaddexp(0, base + v) - win * (base + v)]
                for k, v in weights.items()
            }
            score(rows, d, plan, split, "winner", prices, ["win", "nll"], "zero")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasebalanceprice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
