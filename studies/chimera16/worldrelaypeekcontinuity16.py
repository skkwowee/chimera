"""Separate recent firearm cadence from detonation-relative shot timing."""

from pathlib import Path

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from recoverfield16 import rays
from rippleflash16 import clock
from worldrelaypeekrecovery16 import OUT, Recovery, run


class Continuity(Recovery):
    def estimate(self, d, t, x, mask, name):
        rem = super().estimate(d, t, x, mask, name)
        if name == "live":
            self.x = x
        return rem

    def shots(self, d, t, x, mask, name):
        duration, age, _, _ = clock(dict(r=d.key.to_numpy(), tick=t + 1), self.bank, 0)
        active = (age < 384) & np.isclose(x[:, :, 14], duration) & (duration - age / 64 >= 0.1)
        before, after, recent, prior, same = [np.zeros_like(active) for _ in range(5)]
        for k, row in enumerate(d.itertuples()):
            lo, hi = np.searchsorted(self.log[:, 0], [row.key, row.key + 1])
            _, time, a, _, gun, kind, _ = self.log[lo:hi].T
            ok = (gun == 1) & (kind == 2) & (a >= 0) & (a < 10) & (time <= t[k])
            who = a[ok].astype(int)
            lag = t[k] - time[ok]
            rel = age[k, who] - lag
            for dest, take in [
                (recent, lag < 12),
                (prior, (lag >= 12) & (lag < 24)),
                (before, (rel < 0) & (rel >= -12)),
                (after, rel > 0),
                (same, rel == 0),
            ]:
                dest[k, who[take]] = True
        use = mask & active
        self.stats.append(
            dict(
                group=name,
                n=mask.sum(),
                active=use.sum(),
                before=(use & before).sum(),
                same_tick=(use & same).sum(),
                after=(use & after).sum(),
                both=(use & after & before).sum(),
                recent=(use & recent).sum(),
                recent_and_prior=(use & recent & prior).sum(),
            )
        )
        return recent, prior, active, active & before, active & after, active & before & after

    def __call__(self, d, i, j, lead, live, log, actual, b, z):
        base = super().__call__(d, i, j, lead, live, log, actual, b, z)["base"]
        self.log = log
        self.stats = []
        flags = self.shots(d, d.tick.to_numpy() + 32, self.x, live, "live")
        r = np.arange(len(d))[:, None]
        peer = rotate(live)

        def add(swap=False, full=False):
            cols = []
            for a, aim in [(i, base[:, :40, -7]), (j, base[:, :40, -4])]:
                for val in flags if full else flags[:2]:
                    f = val[r, peer[r, a] if swap else a]
                    cols.extend([f, f * aim])
            extra = np.pad(np.stack(cols, 2), ((0, 0), (0, 1), (0, 0)))
            return np.concatenate([base[:, :, :-2], extra, base[:, :, -2:]], 2)

        return dict(base=base, cadence=add(), flash=add(full=True), swap=add(True, True))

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
        mask = np.zeros(x.shape[:2], bool)
        mask[np.arange(len(x)), a[ok]] = (wall & ~smoke)[np.arange(len(x)), a[ok], b[ok]]
        self.shots(frame, tick[ok] - 1, x, mask, "injury_minus_one_open_ray")
        table = pd.DataFrame(self.stats)
        print(table.to_string(index=False))
        table.to_csv(OUT / "worldrelaypeekcontinuity16_counts.csv", index=False)


if __name__ == "__main__":
    audit = Continuity()
    y, stamp = run(audit, "flash", ("base", "cadence", "swap"), "worldrelaypeekcontinuity16", landmark=32)
    audit.audit(y, stamp)
    old = pd.read_csv(Path(__file__).parent / "development/worldrelaypeeklandmark16_scores.csv")
    new = pd.read_csv(OUT / "worldrelaypeekcontinuity16_scores.csv")
    np.testing.assert_allclose(new.query("ref=='base'").baseline, old.query("ref=='role'").brier, atol=1e-7)
