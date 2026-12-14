"""Paired development differences for progressively richer player observations."""

import numpy as np
import pandas as pd
from dimensions14 import CHANNELS
from features14 import OUT, ROOT
from score_identity14 import FIXED, predictions
from search14 import scoring, target
from slices14 import slices


def main():
    d = pd.read_csv(OUT / "rows.csv")
    idx = np.flatnonzero(d.fold >= 0)
    np.testing.assert_array_equal(idx, np.arange(len(idx)))
    masks = slices(np.load(ROOT / "history.npy", mmap_mode="r"))
    y = np.load(OUT / "labels.npy")
    rows = []
    for task in ("endpoint", "direction"):
        kind, _, epoch = FIXED[task]
        truth = target(d, y, task)
        probs = {
            mode: predictions(d, idx, mode, kind, epoch, task, prefix="dimensions").astype(float) for mode in CHANNELS
        }
        for label, mask in masks.items():
            take = idx[mask & (truth[idx] >= 0)]
            scores = {mode: scoring(d, truth, take, p[take]) for mode, p in probs.items()}
            previous = "xy"
            for mode, score in scores.items():
                gain = scores[previous] - score
                vs_xy = scores["xy"] - score
                assert len(gain) == 16 and gain.notna().all() and vs_xy.notna().all()
                rows.append(
                    dict(
                        task=task,
                        slice=label,
                        windows=len(take),
                        series=len(score),
                        mode=mode,
                        brier=score.mean(),
                        previous=previous,
                        gain=gain.mean(),
                        better=int((gain > 0).sum()),
                        gain_vs_xy=vs_xy.mean(),
                        better_vs_xy=int((vs_xy > 0).sum()),
                    )
                )
                previous = mode
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "dimensions.csv", index=False)
    print(table[table.slice == "all"].to_string(index=False))


if __name__ == "__main__":
    main()
