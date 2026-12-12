"""Audit cross-cohort overlaps by unordered, side-agnostic early movement fingerprints."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

out = Path("outputs/chimera09")
sets = [
    ("training", Path("outputs/chimera08"), "archive"),
    ("Budapest", Path("outputs/chimera07"), "windows"),
    ("StarSeries", Path("outputs/chimera08"), "windows"),
    ("replication", out / "replication", "windows"),
]
tables = []
for name, folder, stem in sets:
    d = pd.read_csv(folder / f"{stem}.csv")
    h = np.load(folder / ("archive.npy" if stem == "archive" else "history.npy"))
    assert len(d) == len(h)
    rows = []
    for i in np.flatnonzero((d.seconds == 4) & (h[:, -1, :, 2] > 0).all(axis=1)):
        # Five unordered player trajectories including post-freeze motion.
        # A coarse invariant uses horizontal distances over the last two seconds.
        xy = h[i, -5:, :, :2].astype(np.float64)
        if np.max(np.linalg.norm(xy[-1] - xy[0], axis=1)) < 20:
            continue
        a, b = np.triu_indices(5, 1)
        pairwise = np.sort(np.linalg.norm(xy[:, a] - xy[:, b], axis=-1), axis=1)
        codes = []
        for resolution in (1, 32):
            q = np.rint(pairwise / resolution).astype("<i4")
            codes.append(hashlib.sha256(q.tobytes()).hexdigest())
        rows.append((name, str(d.series.iloc[i]), int(d.freeze_end.iloc[i]), int(d.side.iloc[i]), *codes))
    frame = pd.DataFrame(rows, columns=["cohort", "series", "freeze", "side", "fine", "coarse"])
    print(name, "windows", len(frame), "series covered", frame.series.nunique(), "of", d.series.nunique())
    assert frame.series.nunique() == d.series.nunique()
    tables.append(frame)
f = pd.concat(tables, ignore_index=True)
for key in ("fine", "coarse"):
    groups = f.groupby(key).cohort.transform("nunique")
    collisions = f[groups > 1]
    print(key, "cross-cohort collisions", len(collisions))
    if len(collisions):
        print(collisions.head(10))
    if key == "fine":
        assert collisions.empty
f.to_csv(out / "overlap.csv.gz", index=False)
print("The check can miss resampled, differently parsed or partially overlapping replays.")
