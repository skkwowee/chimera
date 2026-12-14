"""Compare intact and ablated networks at fixed development checkpoints."""

import numpy as np
import pandas as pd
from blend14 import project, read
from features14 import OUT, ROOT
from identity14 import STAGES
from joint14 import SEEDS
from search14 import scoring, target
from slices14 import slices

FIXED = {
    "win": ("now", "activityNow-e2-n3", 2),
    "endpoint": ("outcome", "rankPool-e12-n3", 12),
    "direction": ("direction", "activityStrong-e8-n3", 8),
}


def predictions(d, idx, mode, kind, epoch, task, prefix="identity"):
    pred = np.full((len(SEEDS), len(idx), 6), np.nan, dtype=np.float32)
    for i, seed in enumerate(SEEDS):
        for fold in range(8):
            file = OUT / f"{prefix}_{mode}" / f"{kind}-{seed}-{fold}.npz"
            with np.load(file) as z:
                np.testing.assert_array_equal(z["idx"], np.flatnonzero(d.fold == fold))
                pred[i, z["idx"]] = z["p"][STAGES.index(epoch)]
    assert np.isfinite(pred).all()
    return project(pred.mean(0), task)


def main():
    d = pd.read_csv(OUT / "rows.csv")
    y = np.load(OUT / "labels.npy")
    idx = np.flatnonzero(d.fold >= 0)
    np.testing.assert_array_equal(idx, np.arange(len(idx)))
    masks = slices(np.load(ROOT / "history.npy", mmap_mode="r"))
    rows = []
    for task, (kind, name, epoch) in FIXED.items():
        truth = target(d, y, task)
        full = read(d, idx, name, task).astype(float)
        for mode in ["static", "average", "shuffle"]:
            if kind == "now" and mode == "shuffle":
                continue
            altered = predictions(d, idx, mode, kind, epoch, task).astype(float)
            for label, mask in masks.items():
                take = idx[mask & (truth[idx] >= 0)]
                intact = scoring(d, truth, take, full[take])
                ablated = scoring(d, truth, take, altered[take])
                diff = ablated - intact
                assert len(diff) == 16 and diff.notna().all()
                rows.append(
                    dict(
                        task=task,
                        model=name,
                        ablation=mode,
                        slice=label,
                        windows=len(take),
                        series=len(diff),
                        intact=intact.mean(),
                        ablated=ablated.mean(),
                        intact_gain=diff.mean(),
                        intact_better=int((diff > 0).sum()),
                    )
                )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "identity.csv", index=False)
    print(table[table.slice == "all"].to_string(index=False))


if __name__ == "__main__":
    main()
