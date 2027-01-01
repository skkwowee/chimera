"""Test detonation-relative recovery at a fixed half-second landmark."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from recoverfield16 import degrees, rays
from rippleflash16 import clock
from worldrelaypeeklandmark16 import design_by_helper
from worldrelaypeeklanes16 import OUT, Lanes, run


class Recovery(Lanes):
    def estimate(self, d, t, x, mask, name):
        duration, age, _, _ = clock(dict(r=d.key.to_numpy(), tick=t + 1), self.bank, 0)
        raw = x[:, :, 14]
        flag = raw >= 0.1
        match = flag & (age < 384) & np.isclose(duration, raw)
        rem = np.where(match, np.maximum(0, duration - age / 64), np.where(flag, raw, 0))
        self.rows.append(
            dict(
                group=name,
                n=mask.sum(),
                flag=(flag & mask).sum(),
                matched=(match & mask).sum(),
                expired=(match & mask & (rem == 0)).sum(),
                under_threshold=(match & mask & (rem < 0.1)).sum(),
            )
        )
        return rem

    def __call__(self, d, i, j, lead, live, log, actual, b, z):
        base = super().__call__(d, i, j, lead, live, log, actual, b, z)["current"]
        self.info = d, i, j
        self.rows = []
        bank = []
        poses = np.empty((len(d), 2, 10, 15), np.float32)
        for (series, demo), g in d.groupby(["series", "demo"]):
            key = f"{series}_{demo}"
            bank.append(np.load(OUT / "rippleflash_local" / (key + ".npy")))
            with np.load(Path(os.environ["BRAUNITE_CACHE"]) / "crocoitefeed" / (key + ".npz")) as f:
                poses[g.index] = f["x"][g.row.to_numpy(), 6:9:2]
        self.bank = np.vstack(bank)
        old, x = poses.transpose(1, 0, 2, 3)
        t = d.tick.to_numpy() + 32
        rem = self.estimate(d, t, x, live, "live")
        self.estimate(d, t, x, live & (old[:, :, 14] == x[:, :, 14]), "unchanged_16_ticks")
        wall, smoke = rays(d, x, d.age.to_numpy() + 0.5)
        aim = np.exp(-degrees(x) / 20)
        r = np.arange(len(d))[:, None]

        def design(weight):
            clear = (wall & ~smoke) * weight[:, :, None]
            return design_by_helper(z, i, j, r, actual[1], aim, aim, clear)

        np.testing.assert_allclose(base, design(x[:, :, 14] < 0.1))
        weight = np.exp(-rem / 0.5).astype(np.float32)
        return dict(
            base=base,
            adjusted=design(weight),
            swap=design(weight[r, rotate(live)]),
            ignore=design(np.ones_like(weight)),
            binary=design(rem < 0.1),
        )

    def audit(self, y, stamp):
        d, i, j = self.info
        u, h = np.where(self.groups["blocked"] & np.eye(41, dtype=bool)[y, :40])
        a, b = i[u, h], j[u, h]
        frame = d.iloc[u].reset_index(drop=True)
        tick = frame.tick.to_numpy() + stamp[u]
        with np.load(OUT / "refugegrid-local.npz") as f:
            keys = pd.MultiIndex.from_arrays([f[k] for k in ["r", "tick", "i", "j"]])
            ids = keys.get_indexer(pd.MultiIndex.from_arrays([frame.key, tick, a, b]))
            ok = ids >= 0
            assert f["off"][4] == -1 and ok.sum() == 25
            x = f["x"][ids[ok], 4]
        frame = frame.iloc[ok].reset_index(drop=True)
        wall, smoke = rays(frame, x, frame.age.to_numpy() + (stamp[u][ok] - 1) / 64)
        r = np.arange(len(x))
        mask = np.zeros(x.shape[:2], bool)
        mask[r, a[ok]] = (wall & ~smoke)[r, a[ok], b[ok]]
        self.estimate(frame, tick[ok] - 1, x, mask, "injury_minus_one_open_ray")
        table = pd.DataFrame(self.rows)
        print(table)
        table.to_csv(OUT / "worldrelaypeekrecovery16_counts.csv", index=False)


if __name__ == "__main__":
    audit = Recovery()
    y, stamp = run(audit, "adjusted", ("base", "swap", "ignore", "binary"), "worldrelaypeekrecovery16", landmark=32)
    audit.audit(y, stamp)
    old = pd.read_csv(Path(__file__).parent / "development/worldrelaypeeklandmark16_scores.csv")
    new = pd.read_csv(OUT / "worldrelaypeekrecovery16_scores.csv")
    np.testing.assert_allclose(new.query("ref=='base'").baseline, old.query("ref=='role'").brier, atol=1e-7)
