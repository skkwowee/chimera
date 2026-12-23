"""Fold-local ray pattern tables with hierarchical shrinkage.
Score on surviving pairs, never use future eligibility as an input."""

import numpy as np
import pandas as pd
from crocoiteeuclaseonyxedgenet16 import SPLITS
from crocoiteeuclasezincitesight16 import DATA, OUT, RAY, load, paircost, score, units


def table(b, split, code, mask, y, bins, parent, strength):
    row, who, k = np.where(mask)
    j = code[row, who, k]
    target = y[row, who, k]
    pred = np.zeros_like(y, dtype=float)
    counts = np.bincount(row * bins + j, minlength=len(y) * bins).reshape(len(y), bins)
    goals = np.bincount(row * bins + j, weights=target, minlength=len(y) * bins).reshape(len(y), bins)
    for train, test in zip(b[split + "_tr"], b[split + "_te"], strict=True):
        total = counts[train].sum(0)
        hits = goals[train].sum(0)
        p = (hits + strength * parent) / (total + strength)
        pred[test] = p[code[test]]
    return pred


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    with np.load(DATA) as f:
        q = dict(f)
    with np.load(RAY) as f:
        bank = dict(f)
    rows = []
    for col, tick in enumerate((8, 16, 32)):
        mask = q["eligible"][:, :, :, col]
        y = q["truth"][:, :, :, col]
        now = q["static"].astype(int)
        instant = bank["instant"][:, :, :, col].astype(int)
        forward = bank["forward"][:, :, :, col].astype(int)
        short = bank["short"][:, :, :, col].astype(int)
        prev = bank["old"][:, :, :, col].astype(int)
        reverse = bank["reverse"][:, :, :, col].astype(int)
        for split in SPLITS:
            val = {}
            for name, code, width in [
                ("fast", now + 2 * instant, 4),
                ("slow", now + 2 * forward, 4),
                ("older", now + 2 * prev, 4),
                ("joint", now + 2 * instant + 4 * forward + 8 * short, 16),
                ("negative", now + 2 * reverse, 4),
            ]:
                pred = table(b, split, code, mask, y, width, (np.arange(width) % 2) * 0.98 + 0.01, 10)
                val[name] = pred
            val["instant"] = instant
            val["forward"] = forward
            val["soft"] = (instant + now) * 0.5
            for scope, eligible in dict(
                all=mask, hidden=mask & (now == 0), disagree=mask & (instant != forward)
            ).items():
                plan = units(dict(r=ids), r, {scope: eligible.any((1, 2))})
                costs = {key: paircost(p, y, eligible) for key, p in val.items()}
                for ref in ("instant", "slow", "fast"):
                    score(rows, d, plan, split, "tick" + str(tick), costs, ["brier"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasezincitepool.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
