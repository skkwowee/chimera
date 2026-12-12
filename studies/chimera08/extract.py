"""Build forecast windows from local StarSeries replays."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

root = Path("data/staging/2026-09-starseries")
out = Path("outputs/chimera08")
rows = []
hist = []
i, j = np.triu_indices(5, 1)
for hdr in sorted(root.glob("*/parsed-v2/*_header.json")):
    info = json.loads(hdr.read_text())
    if "StarLadder StarSeries Fall 2026" not in info["server_name"]:
        continue
    name = hdr.name.removesuffix("_header.json")
    rounds = json.loads((hdr.parent / f"{name}_rounds.json").read_text())
    ticks = np.unique([r["freeze_end"] + k * 32 for r in rounds for k in range(71)])
    df = pd.read_parquet(hdr.parent / f"{name}_ticks.parquet", columns=["tick", "side", "steamid", "X", "Y", "health"])
    df = df[df.tick.isin(ticks)].copy()
    df["live"] = (df.health > 0).astype(float)
    print(name, len(df), flush=True)
    for side, label in enumerate(["t", "ct"]):
        a = df[df.side == label].set_index(["tick", "steamid"])[["X", "Y", "live"]]
        assert a.index.is_unique
        for r in rounds:
            start = r["freeze_end"]
            ids = a.loc[start].sort_index().index if start in a.index.levels[0] else []
            if len(ids) != 5:
                continue
            grid = pd.MultiIndex.from_product([start + 32 * np.arange(71), ids])
            pos = a.reindex(grid).to_numpy(dtype=np.float32).reshape(71, 5, 3)
            for sec in range(4, 31, 2):
                t = 2 * sec
                if start + 64 * sec >= r["end"]:
                    continue
                x = pos[t - 8 : t + 1]
                if not np.isfinite(x).all():
                    continue
                live = x[-1, :, 2] > 0
                valid = live[i] & live[j]
                if not valid.any():
                    continue
                # Use last live observation through death or round end.
                stop = min(t + 10, (r["end"] - start) // 32)
                future = pos[t : stop + 1]
                last = np.where(future[:, :, 2] > 0, np.arange(len(future))[:, None], 0).max(0)
                xy = future[last, np.arange(5), :2]

                def spread(p, valid=valid):
                    return np.linalg.norm(p[i] - p[j], axis=1)[valid].mean()

                delta = spread(xy) - spread(x[-1, :, :2])
                assert np.isfinite(delta)
                rows.append(
                    [
                        name,
                        hdr.parents[1].name,
                        info["map_name"],
                        start,
                        start + 64 * sec,
                        side,
                        sec,
                        int(delta > 100),
                        int(delta < -100),
                        stop == t + 10,
                    ]
                )
                hist.append(x)
d = pd.DataFrame(
    rows,
    columns=[
        "demo",
        "series",
        "map",
        "freeze_end",
        "tick",
        "side",
        "seconds",
        "expanded",
        "contracted",
        "full",
    ],
)
print(d.groupby("map").size(), d.series.nunique(), d.demo.nunique(), d.full.mean())
assert not d.duplicated(["demo", "tick", "side"]).any()
d.to_csv(out / "windows.csv", index=False)
np.save(out / "history.npy", np.stack(hist))
