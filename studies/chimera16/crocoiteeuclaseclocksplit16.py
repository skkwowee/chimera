"""Hold overall support incidence fixed while changing the timing model.
Conditional metrics on realized contacts are diagnostics only."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import units
from crocoiteeuclaseclockrates16 import (
    CAL,
    FILE,
    OLD,
    OUT,
    PAIR,
    PAIRS,
    POOL,
    development,
    groups,
    predictions,
    references,
    sample,
    score,
)


def share(v):
    return v[:, 1] / v.sum(1).clip(1e-12)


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
        q = a["q"]
        y = f["y"][:, :, :, 0].sum(1)
        known = y.sum(1) > 0
        hidden = ~a["support"][:, :, 0].any(1)
        positive = units(dict(r=z["r"][a["s"]]), q, dict(positive=known, hidden=known & hidden))
        for split, mean, local, phase in references(a, z, d, y):
            pp = predictions(a, f, p, b, old, cal, split)
            ratios = {
                k: share(v.sum(1))
                for k, v in pp.items()
                if k in ("joint", "history", "balanced", "mute", "pool", "still", "scale", "back")
            }
            ratios.update(mean=share(mean), geometry=share(local), clock=share(phase), half=q * 0 + 0.5)
            anchor = pp["flat"].sum((1, 2))
            costs = {
                k: np.c_[(r * anchor - y[:, 1]) ** 2, ((1 - r) * anchor - y[:, 0]) ** 2] for k, r in ratios.items()
            }
            score(rows, d, plan, split, "fixed_incidence", costs, ["late", "early"], "history")
            risk = {
                k: np.c_[(v - y[:, 1]) ** 2, -np.log(np.where(y[:, 1] > 0, v, 1 - v).clip(1e-8))]
                for k, v in ratios.items()
            }
            score(rows, d, positive, split, "given_hit", risk, ["brier", "nll"], "history")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseclocksplit.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
