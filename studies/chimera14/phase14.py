"""Development-only matched comparisons stratified by observed objective status."""

import numpy as np
import pandas as pd
from blend14 import read
from features14 import OUT
from search14 import TASKS, scoring, target

PAIRS = [
    ("tree-groupW-7-180", "tree-clockW-7-180"),
    ("tree-groupW-7-180", "tree-paceW-7-180"),
    ("tree-clockW-7-180", "tree-priorW-7-180"),
    ("tree-priorW-7-180", "tree-activeW-7-180"),
    ("tree-compact-7-180", "tree-active-7-180"),
    ("group-e12-n3", "past-e12-n3"),
    ("past-e12-n3", "activity-e12-n3"),
    ("pastSwing-e8-n3", "activitySwing-e8-n3"),
]


def compare(pairs, masks, output):
    d = pd.read_csv(OUT / "rows.csv")
    idx = np.flatnonzero(d.fold >= 0)
    np.testing.assert_array_equal(idx, np.arange(len(idx)))
    y = np.load(OUT / "labels.npy")
    results = []
    for task in TASKS:
        truth = target(d, y, task)
        predictions = {
            k: read(d, idx, k, task).astype(float) for k in sorted({name for pair in pairs for name in pair})
        }
        for phase, mask in masks.items():
            select = idx[mask & (truth[idx] >= 0)]
            subset = d.iloc[select]
            rounds = subset.groupby(["series", "demo", "round"]).ngroups
            scores = {k: scoring(d, truth, select, p[select]) for k, p in predictions.items()}
            for a, b in pairs:
                diff = scores[a] - scores[b]
                assert len(diff) == subset.series.nunique() and diff.notna().all()
                results.append(
                    dict(
                        task=task,
                        phase=phase,
                        baseline=a,
                        variant=b,
                        windows=len(select),
                        rounds=rounds,
                        series=len(diff),
                        improved=int((diff > 0).sum()),
                        baseline_brier=scores[a].mean(),
                        variant_brier=scores[b].mean(),
                        gain=diff.mean(),
                    )
                )
    table = pd.DataFrame(results)
    table.to_csv(OUT / output, index=False)
    return table


def main():
    d = pd.read_csv(OUT / "rows.csv")
    idx = np.flatnonzero(d.fold >= 0)
    with np.load(OUT / "history_features.npz") as f:
        duration = f["prior"][idx, 0]
        np.testing.assert_array_equal(duration > 0, f["phase"][idx, 3] > 0)
    masks = {
        "all": np.ones(len(idx), bool),
        "inactive": duration == 0,
        "active": duration > 0,
        "active_over_8s": duration > 8,
    }
    table = compare(PAIRS, masks, "phase.csv")
    print(table.loc[table.phase == "all", ["task", "baseline", "variant", "improved", "gain"]].to_string(index=False))
    print(table.loc[(table.task == "endpoint") & (table.variant == "tree-clockW-7-180")].to_string(index=False))


if __name__ == "__main__":
    main()
