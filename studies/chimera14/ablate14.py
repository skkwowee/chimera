"""Matched comparisons on development series, without uncertainty claims after selection."""

import numpy as np
import pandas as pd
from blend14 import read
from features14 import OUT
from search14 import TASKS, scoring, target

PAIRS = [
    ("weighted-e16-n3", "group-e16-n3"),
    ("groupSolo-e16-n3", "group-e16-n3"),
    ("groupShort-e16-n3", "group-e16-n3"),
    ("tree-allW-7-180", "tree-groupW-7-180"),
]


def main():
    d = pd.read_csv(OUT / "rows.csv")
    y = np.load(OUT / "labels.npy")
    idx = np.flatnonzero(d.fold >= 0)
    rows = []
    for task in TASKS:
        truth = target(d, y, task)
        scores = {
            name: scoring(d, truth, idx, read(d, idx, name, task).astype(float))
            for name in sorted({k for pair in PAIRS for k in pair})
        }
        for a, b in PAIRS:
            diff = scores[a] - scores[b]
            assert len(diff) == 16 and diff.notna().all()
            rows.append(
                dict(
                    task=task,
                    baseline=a,
                    variant=b,
                    mean_gain=diff.mean(),
                    median_gain=diff.median(),
                    improved_series=int((diff > 0).sum()),
                    series=len(diff),
                )
            )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "ablation.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
