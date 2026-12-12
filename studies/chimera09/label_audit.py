"""Rebuild the replication targets from individual 64 Hz tracks with a second distance implementation."""

import json
import os
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

base = Path("outputs/chimera09/replication")
d = pd.read_csv(base / "windows.csv")
h = np.load(base / "history.npy")
data = json.loads((base / "cohort.json").read_text())
audit = []


def mean_dist(x):
    return np.mean([np.hypot(*(x[i] - x[j])) for i, j in combinations(range(len(x)), 2)])


for item in data:
    if time.time() >= int(os.environ.get("CHIMERA_DEADLINE", "1797093960")):
        raise SystemExit("cutoff")
    p = Path("data/staging") / item["study"] / item["match"] / "parsed-v2"
    name = item["stem"]
    ends = {
        r["freeze_end"]: r["end"]
        for r in json.loads((p / f"{name}_rounds.json").read_text())
        if r["freeze_end"] is not None
    }
    table = pq.read_table(
        p / f"{name}_ticks.parquet", columns=["tick", "steamid", "side", "health", "X", "Y"]
    ).to_pandas()
    take = d[d.demo == name]
    print(name, len(take), flush=True)
    for (start, side), group in take.groupby(["freeze_end", "side"]):
        end = ends[start]
        segment = table[
            (table.tick >= start) & (table.tick <= min(end, start + 35 * 64)) & (table.side == ["t", "ct"][side])
        ]
        alive = segment[segment.health > 0]
        players = sorted(alive.loc[alive.tick == start, "steamid"])
        assert len(players) == 5
        grid = alive.pivot(index="tick", columns="steamid", values=["X", "Y"]).reindex(
            index=range(start, min(end, start + 35 * 64) + 1), columns=pd.MultiIndex.from_product([["X", "Y"], players])
        )
        xy = grid.to_numpy(dtype=np.float64).reshape(-1, 2, 5).transpose(0, 2, 1)
        for r in group.itertuples():
            t = r.tick - start
            active = np.isfinite(xy[t]).all(1)
            stored = h[r.Index]
            np.testing.assert_array_equal(active, stored[-1, :, 2] > 0)
            np.testing.assert_allclose(xy[t - 256 : t + 1 : 32, active], stored[:, active, :2], rtol=0, atol=0.001)
            now = mean_dist(xy[t, active])
            future = xy[t : t + 321, active]

            def change(step, future=future, now=now):
                sampled = future[::step]
                pos = np.array([q[np.isfinite(q).all(1)][-1] for q in sampled.transpose(1, 0, 2)])
                return mean_dist(pos) - now

            sparse = change(32)
            dense = change(1)
            audit.append([r.Index, sparse, dense, (len(future) == 321 and np.isfinite(future).all())])
a = pd.DataFrame(audit, columns=["idx", "delta_2hz", "delta_64hz", "complete_live"]).set_index("idx").sort_index()
np.testing.assert_array_equal(a.index, d.index)
np.testing.assert_array_equal(a.delta_2hz > 100, d.expanded)
np.testing.assert_array_equal(a.delta_2hz < -100, d.contracted)
a.to_csv(base / "label_audit.csv")
y = (a.delta_64hz > 100).astype(int)
print("Expansion labels changed using native ticks", int((y != d.expanded).sum()))
pred = pd.read_csv(base / "predictions.csv.gz")
arms = ["shared", "heads", "padded", "motion"]
for title, target, keep in [
    ("original", d.expanded, np.ones(len(d), bool)),
    ("native", y, np.ones(len(d), bool)),
    ("complete-live", y, a.complete_live),
]:
    errors = []
    for _block, g in pred.groupby("block"):
        g = g.reset_index(drop=True)
        for col in ["series", "tick", "side", "freeze_end"]:
            np.testing.assert_array_equal(g[col], d[col])
        errors.append(g.loc[keep, arms].sub(target[keep], axis=0).pow(2).groupby(d.series[keep]).mean())
    means = sum(errors) / len(errors)
    diff = means.padded - means.motion
    boot = np.random.default_rng(912).choice(diff, (20000, len(diff))).mean(1)
    print(
        title,
        int(keep.sum()),
        means.mean().round(7).to_dict(),
        sum(diff > 0),
        diff.mean(),
        np.quantile(boot, [0.025, 0.975]),
    )
