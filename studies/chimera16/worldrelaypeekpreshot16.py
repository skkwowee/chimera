"""Audit coverage of poses before helper shots separately from fixed-clock training."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from recoverfield16 import degrees, rays
from worldrelaypeeklanes16 import OUT, Lanes, run


class Shots(Lanes):
    def __call__(self, d, i, j, lead, live, log, actual, b, z):
        base = super().__call__(d, i, j, lead, live, log, actual, b, z)["current"]
        self.info = d, i, j, log
        r = np.arange(len(d))[:, None]
        peer = rotate(live)

        def add(fire):
            recent = np.where(fire <= 32, np.exp((fire.clip(max=32) - 32) / 16), 0)
            cols = [recent, actual[1] * recent, (fire <= 32) * actual[1]]
            extra = np.pad(np.stack(cols, 2), ((0, 0), (0, 1), (0, 0)))
            return np.concatenate([base[:, :, :-2], extra, base[:, :, -2:]], 2)

        actor = np.full(live.shape, 999)
        actor[r, i] = self.fire
        return dict(base=base, fire=add(self.fire), swap=add(actor[r, peer[r, i]]))

    def audit(self, y, stamp):
        d, i, j, log = self.info
        u, h = np.where(self.groups["blocked"])
        shooter, target = i[u, h], j[u, h]
        success = y[u] == h
        assert success.sum() == 26
        trigger = np.full(len(h), 999)
        for q, row in enumerate(d.itertuples()):
            lo, hi = np.searchsorted(log[:, 0], [row.key, row.key + 1])
            _, tick, a, _, gun, kind, _ = log[lo:hi].T
            dt = tick - row.tick
            stop = stamp[q] or 128
            valid = (dt > 32) & (dt <= stop) & (gun == 1) & (kind == 2)
            for k in np.flatnonzero(u == q):
                trigger[k] = dt[valid & (a == shooter[k])].min(initial=999)
        fired = trigger <= 128
        covered = np.zeros(len(h), bool)
        poses = np.zeros((len(h), 3, 10, 15), np.float32)
        for (series, demo), g in d.groupby(["series", "demo"]):
            candidates = np.flatnonzero(fired & np.isin(u, g.index))
            if not len(candidates):
                continue
            with np.load(Path(os.environ["BRAUNITE_CACHE"]) / "crocoiteonair" / f"{series}_{demo}.npz") as f:
                lookup = {(a, b, c): idx for idx, (a, b, c) in enumerate(zip(f["r"], f["i"], f["t"], strict=True))}
                x = f["x"]
                for k in candidates:
                    row = d.iloc[u[k]]
                    idx = lookup.get((row.key, shooter[k], row.tick + trigger[k]))
                    if idx is not None:
                        covered[k] = True
                        poses[k] = x[idx, 2:5]
        ix = np.flatnonzero(covered)
        frame = d.iloc[np.repeat(u[ix], 3)].reset_index(drop=True)
        x = poses[ix].reshape(-1, 10, 15)
        t = np.repeat(trigger[ix], 3) + np.tile([-16, -8, -1], len(ix))
        wall, smoke = rays(frame, x, frame.age.to_numpy() + t / 64)
        r = np.arange(len(x))
        a, b = np.repeat(shooter[ix], 3), np.repeat(target[ix], 3)
        valid = (x[r, a, 5] > 0) & (x[r, b, 5] > 0)
        clear = (wall[r, a, b] & ~smoke[r, a, b] & (x[r, a, 14] < 0.1) & valid).reshape(-1, 3)
        aimed = (degrees(x)[r, a, b] < 10).reshape(-1, 3)
        rows = []
        for label, keep in [("response", success), ("other", ~success)]:
            take = keep[ix]
            for k, lag in enumerate([16, 8, 1]):
                seen = take & clear[:, k]
                rows.append(
                    dict(
                        group=label,
                        lag=lag,
                        candidates=sum(keep),
                        fired=sum(fired & keep),
                        cached=sum(take),
                        live=sum(take & valid.reshape(-1, 3)[:, k]),
                        clear=sum(seen),
                        clear_aligned=sum(seen & aimed[:, k]),
                        after_landmark=sum(take & (trigger[ix] - lag > 32)),
                    )
                )
        table = pd.DataFrame(rows)
        print(table.to_string(index=False))
        table.to_csv(OUT / "worldrelaypeekpreshot16_counts.csv", index=False)


if __name__ == "__main__":
    shots = Shots()
    y, stamp = run(shots, "fire", ("base", "swap"), "worldrelaypeekpreshot16", landmark=32)
    shots.audit(y, stamp)
    old = pd.read_csv(Path(__file__).parent / "development/worldrelaypeeklandmark16_scores.csv")
    new = pd.read_csv(OUT / "worldrelaypeekpreshot16_scores.csv")
    np.testing.assert_allclose(new.query("ref=='base'").baseline, old.query("ref=='role'").brier, atol=1e-7)
