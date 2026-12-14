"""Development diagnostics using only current and past information to define slices."""

import json

import numpy as np
import pandas as pd
from blend14 import project, read
from calibrate14 import combine
from features14 import HERE, OUT, ROOT
from search14 import TASKS, scoring, target


def slices(h):
    active = h[:, -1, :, 5] > 0
    sizes = active.reshape(-1, 2, 5).sum(2)
    even = sizes[:, 0] == sizes[:, 1]
    intact = active.all(1)
    changed = np.any((h[:, 0, :, 5] > 0) != active, axis=1)
    moved = np.linalg.norm(h[:, -1, :, :3] - h[:, 0, :, :3], axis=2)
    mobile = (active & (moved > 200)).sum(1)
    return {
        "all": np.ones(len(h), bool),
        "full_rosters": intact,
        "even_reduced": even & ~intact,
        "uneven": ~even,
        "recent_roster_change": changed,
        "stable_roster": ~changed,
        "majority_moved": 2 * mobile > active.sum(1),
        "minority_or_half_moved": 2 * mobile <= active.sum(1),
    }


def main():
    d = pd.read_csv(OUT / "rows.csv")
    idx = np.flatnonzero(d.fold >= 0)
    np.testing.assert_array_equal(idx, np.arange(len(idx)))
    y = np.load(OUT / "labels.npy")
    masks = slices(np.load(ROOT / "history.npy", mmap_mode="r"))
    win = pd.read_csv(ROOT / "expanded/predictions.csv").state.values
    with np.load("outputs/chimera13/held.npz") as z:
        control = np.column_stack([win, z["endpoint"]])
    specs = json.loads((HERE / "development/pool8.json").read_text())
    rows = []
    for task in TASKS:
        truth = target(d, y, task)
        spec = specs[task]
        pred = {k: read(d, idx, k, task) for k in spec["neural"] + spec["trees"]}
        p = combine(pred, **{k: spec[k] for k in ["neural", "trees", "power", "share"]})
        ref = project(control, task)
        for label, mask in masks.items():
            take = idx[mask & (truth[idx] >= 0)]
            a = scoring(d, truth, take, ref[take])
            b = scoring(d, truth, take, p[take])
            if label == "all":
                np.testing.assert_allclose(b.mean(), spec["brier"])
            rows.append(
                dict(
                    task=task,
                    slice=label,
                    windows=len(take),
                    rounds=d.iloc[take].groupby(["series", "demo", "round"]).ngroups,
                    series=len(a),
                    control=a.mean(),
                    candidate=b.mean(),
                    gain=(a - b).mean(),
                    improved=int((a > b).sum()),
                )
            )
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "slices8.csv", index=False)
    print(frame[frame.task == "direction"].to_string(index=False))


if __name__ == "__main__":
    main()
