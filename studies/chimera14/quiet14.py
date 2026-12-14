"""Matched movement-slice comparisons using unchanged architectures and loss settings."""

import numpy as np
from features14 import ROOT
from phase14 import compare
from slices14 import slices

PAIRS = [
    ("activityNow-e2-n3", "rhythmNow-e2-n3"),
    ("rankPool-e12-n3", "rhythmPool-e12-n3"),
    ("activityStrong-e8-n3", "rhythmStrong-e8-n3"),
    ("tree-activeW-7-180", "tree-rhythmW-7-180"),
    ("tree-rhythmW-7-180", "tree-quietW-7-180"),
    ("tree-compact-7-180", "tree-quiet-7-180"),
]


if __name__ == "__main__":
    masks = slices(np.load(ROOT / "history.npy", mmap_mode="r"))
    table = compare(PAIRS, {k: masks[k] for k in ("all", "majority_moved", "minority_or_half_moved")}, "quiet.csv")
    print(
        table.loc[table.task == "direction", ["phase", "baseline", "variant", "improved", "gain"]].to_string(
            index=False
        )
    )
