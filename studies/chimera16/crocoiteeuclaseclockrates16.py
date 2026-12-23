"""Train-only reference rates and replay-clock calibration."""

import numpy as np
import pandas as pd
from crocoiteeuclaseclockcal16 import FILE as CAL
from crocoiteeuclaseclockcal16 import g
from crocoiteeuclaseclockcompare16 import (
    FILE,
    OLD,
    OUT,
    PAIR,
    PAIRS,
    POOL,
    development,
    groups,
    sample,
    score,
    transfer,
)


def references(a, z, d, y):
    q, j = a["q"], a["j"]
    i = a["s"][q]
    seen = a["support"][:, :, 0].any(1)
    projected = a["support"].any((1, 2))
    facing = (a["focus"] > np.exp(-15 / 12)).any((1, 2))
    strata = seen.astype(int) + 2 * projected + 4 * facing
    rate_weight = 1 / np.bincount(q)[q]
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        global_rate = np.zeros_like(y, dtype=float)
        local = global_rate.copy()
        phase = global_rate.copy()
        for train, test in zip(tr[:, i], te[:, i], strict=True):
            assert not (train & test).any()
            mean = np.average(y[train], weights=rate_weight[train], axis=0)
            global_rate[test] = mean
            for bins, v in ((strata, local), (j, phase)):
                for value in np.unique(bins[test]):
                    t = train & (bins == value)
                    w = rate_weight[t]
                    v[test & (bins == value)] = (w @ y[t] + 10 * mean) / (10 + w.sum())
        yield split, global_rate, local, phase


def predictions(a, f, p, b, old, cal, split):
    pp = transfer(f, old, p, a, b, split)
    pp.update({k: cal[split + "_" + k] for k in ("scale", "intercept")})
    pp["uncal"] = cal[split + "_raw"]
    pp["balanced"] = (pp["history"] + pp["raw"] + pp["mute"] + b[split + "_mute"][:, :, :, 2]) * 0.25
    return pp


def main():
    rows = []
    z = sample()
    d = development()[0]
    with (
        np.load(FILE) as f,
        np.load(PAIRS) as a,
        np.load(PAIR) as p,
        np.load(OLD) as old,
        np.load(POOL) as b,
        np.load(CAL) as cal,
    ):
        plan = groups(a, z)
        y = f["y"][:, :, :, 0].sum(1)
        for split, mean, local, phase in references(a, z, d, y):
            pp = predictions(a, f, p, b, old, cal, split)
            rates = {
                k: v.sum(1)
                for k, v in pp.items()
                if k
                in (
                    "joint",
                    "uncal",
                    "intercept",
                    "scale",
                    "history",
                    "balanced",
                    "dilute",
                    "mute",
                    "pool",
                    "flat",
                    "zero",
                )
            }
            share = mean / mean.sum(1, keepdims=True)
            rates.update(mean=mean, geometry=local, clock=phase, fixed=share * rates["flat"].sum(1, keepdims=True))
            rates["calibrated_mix"] = (rates["scale"] + rates["balanced"]) / 2
            costs = {k: np.c_[(v - y) ** 2, (v.sum(1) - y.sum(1)) ** 2] for k, v in rates.items()}
            for ref, keys in (
                ("history", ["mean", "geometry", "clock", "fixed", "balanced", "scale"]),
                ("balanced", ["mean", "geometry", "fixed", "flat", "pool", "calibrated_mix"]),
                ("uncal", ["scale", "intercept", "joint"]),
            ):
                score(
                    rows, d, plan, split, "timing", {k: costs[k] for k in [ref, *keys]}, ["early", "late", "any"], ref
                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseclockrates.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
