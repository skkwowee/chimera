"""Separate updated helper alignment by sampled clearance and firing history."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from recoverfield16 import degrees, rays
from worldrelaypeeklandmark16 import design_by_helper
from worldrelaypeekrespond16 import OUT, run


class Lanes:
    def __call__(self, d, i, j, lead, live, log, actual, b, z):
        n = len(d)
        r = np.arange(n)[:, None]
        ticks = np.array([8, 16, 24, 32])
        poses = np.empty((n, 4, 10, 15), np.float32)
        for (series, demo), g in d.groupby(["series", "demo"]):
            ids = g.row.to_numpy()
            with np.load(Path(os.environ["BRAUNITE_CACHE"]) / "crocoitefeed" / f"{series}_{demo}.npz") as data:
                np.testing.assert_array_equal(data["t"][ids], g.tick)
                poses[g.index] = data["x"][ids, 5:9]
        frame = d.iloc[np.repeat(np.arange(n), 4)].reset_index(drop=True)
        x = poses.reshape(-1, 10, 15)
        wall, smoke = rays(frame, x, frame.age.to_numpy() + np.tile(ticks, n) / 64)
        lines = (wall & ~smoke & (x[:, :, 14, None] < 0.1)).reshape(n, 4, 10, 10)
        start = np.searchsorted(ticks, lead)
        end = poses[:, -1]
        old = poses[np.arange(n), start]
        assert (((end[:, :, 5] > 0) & (old[:, :, 5] > 0)) | ~live).all()
        current = np.exp(-degrees(end) / 20)
        held = end.copy()
        held[:, :, 3:5] = old[:, :, 3:5]
        frozen = np.exp(-degrees(held) / 20)
        helper = actual[1] & live[r, i] & live[r, j]
        before = lines[r, start[:, None], i, j]
        now = lines[r, 3, i, j]
        first = np.full(i.shape, 999)
        for h, t in enumerate(ticks):
            opened = (start[:, None] <= h) & lines[r, h, i, j]
            first = np.where(opened, np.minimum(first, t), first)
        shot = np.full((n, 10), 999)
        for u, row in enumerate(d.itertuples()):
            lo, hi = np.searchsorted(log[:, 0], [row.key, row.key + 1])
            _, t, a, _, gun, kind, _ = log[lo:hi].T
            dt = t - row.tick
            take = (kind == 2) & (gun == 1) & (a >= 0) & (a < 10) & (dt > lead[u]) & (dt <= 32)
            np.minimum.at(shot[u], a[take].astype(int), dt[take])
        fire = shot[r, i]
        groups = dict(
            new=helper & ~before & now,
            clear=helper & before & now,
            lost=helper & before & ~now,
            blocked=helper & ~before & ~now,
        )
        assert np.array_equal(sum(groups.values()), helper)
        self.groups = groups
        self.first = first
        self.fire = fire
        self.start = ticks[start, None]
        self.turn = current[r, i, j] - frozen[r, i, j]
        groups = dict(
            groups,
            shot=helper & (fire <= 32),
            silent=helper & (fire > 32),
            all_helpers=helper,
            current=np.zeros_like(helper),
        )
        return {key: design_by_helper(z, i, j, r, mask, current, frozen, lines[:, 3]) for key, mask in groups.items()}

    def report(self, y):
        truth = np.eye(41, dtype=bool)[y, :40]
        rows = []
        for name, mask in self.groups.items():
            known = mask & (self.first <= 32) & (self.fire <= 32)
            prior = known & (self.first > self.start) & (self.fire <= self.first - 8)
            after = known & (self.fire > self.first)
            closer = mask & (self.turn > 0.1)
            rows.append(
                dict(
                    group=name,
                    candidates=mask.sum(),
                    hits=(mask & truth).sum(),
                    turns=closer.sum(),
                    hits_turning=(closer & truth).sum(),
                    shots=(mask & (self.fire <= 32)).sum(),
                    clear_and_shot=known.sum(),
                    shot_by_previous_blocked=prior.sum(),
                    shot_after_clear=after.sum(),
                    uncertain=(known & ~prior & ~after).sum(),
                )
            )
        table = pd.DataFrame(rows)
        assert table.hits.sum() == 37
        print(table.to_string(index=False))
        table.to_csv(OUT / "worldrelaypeeklanes16_counts.csv", index=False)


if __name__ == "__main__":
    lanes = Lanes()
    y, _ = run(
        lanes,
        "current",
        ("new", "clear", "lost", "blocked", "shot", "silent", "all_helpers"),
        "worldrelaypeeklanes16",
        landmark=32,
    )
    lanes.report(y)
    old = pd.read_csv(Path(__file__).parent / "development/worldrelaypeeklandmark16_scores.csv")
    new = pd.read_csv(OUT / "worldrelaypeeklanes16_scores.csv")
    np.testing.assert_allclose(
        new.query("ref=='all_helpers'")[["brier", "baseline"]],
        old.query("ref=='helper_frozen'")[["brier", "baseline"]],
        atol=1e-7,
    )
