"""Separate fixed-clock obstruction flags from a retrospective injury pose audit."""

from pathlib import Path

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from recoverfield16 import degrees, rays
from worldrelaypeeklanes16 import OUT, Lanes, run


class Blockers(Lanes):
    def __call__(self, d, i, j, lead, live, log, actual, b, z):
        base = super().__call__(d, i, j, lead, live, log, actual, b, z)["current"]
        self.info = d, i, j, log
        with np.load(OUT / "exactgrid-local.npz") as f:
            idx = pd.Index(f["r"]).get_indexer(d.key)
            assert (idx >= 0).all() and f["offsets"][9] == 32
            np.testing.assert_array_equal(f["tick"][idx], d.tick)
            x = f["x"][idx, 9]
        wall, smoke = rays(d, x, d.age.to_numpy() + 0.5)
        flash = x[:, :, 14] >= 0.1
        r = np.arange(len(d))[:, None]
        peer = rotate(live)

        def add(a, c):
            cols = []
            for u, v in [(a, c), (c, a)]:
                cols.extend([~wall[r, u, v], smoke[r, u, v], flash[r, u]])
            extra = np.pad(np.stack(cols, 2), ((0, 0), (0, 1), (0, 0)))
            return np.concatenate([base[:, :, :-2], extra, base[:, :, -2:]], 2)

        return dict(base=base, split=add(i, j), swap=add(peer[r, i], peer[r, j]))

    def audit(self, y, stamp):
        d, i, j, log = self.info
        u, h = np.where(self.groups["blocked"] & np.eye(41, dtype=bool)[y, :40])
        assert len(u) == 26
        a, b = i[u, h], j[u, h]
        frame = d.iloc[u].reset_index(drop=True)
        tick = frame.tick.to_numpy() + stamp[u]
        first = []
        last = []
        for k, row in enumerate(frame.itertuples()):
            lo, hi = np.searchsorted(log[:, 0], [row.key, row.key + 1])
            _, t, who, _, gun, kind, _ = log[lo:hi].T
            fires = t[(who == a[k]) & (kind == 2) & (gun == 1) & (t > row.tick + 32) & (t <= tick[k])]
            first.append(fires.min())
            last.append(fires.max())
        with np.load(OUT / "refugegrid-local.npz") as f:
            keys = pd.MultiIndex.from_arrays([f[k] for k in ["r", "tick", "i", "j"]])
            ids = keys.get_indexer(pd.MultiIndex.from_arrays([frame.key, tick, a, b]))
            ok = ids >= 0
            np.testing.assert_array_equal(f["off"][2:5], [-16, -8, -1])
            poses = f["x"][ids[ok], 2:5]
        count = ok.sum()
        print(
            "total, same tick last discharge, first discharge, cached",
            len(u),
            sum(tick == last),
            sum(tick == first),
            count,
        )
        d3 = frame.iloc[np.repeat(np.flatnonzero(ok), 3)].reset_index(drop=True)
        lag = np.tile([16, 8, 1], count)
        x = poses.reshape(-1, 10, 15)
        wall, smoke = rays(d3, x, d3.age.to_numpy() + (np.repeat(stamp[u][ok], 3) - lag) / 64)
        r = np.arange(len(x))
        actor, victim = np.repeat(a[ok], 3), np.repeat(b[ok], 3)
        assert ((x[r, actor, 5] > 0) & (x[r, victim, 5] > 0)).all()
        geom = wall[r, actor, victim]
        fog = smoke[r, actor, victim]
        flash = x[r, actor, 14] >= 0.1
        clear = geom & ~fog & ~flash
        aligned = degrees(x)[r, actor, victim] < 10
        rows = []
        for name, subset in [("all", ok), ("first", ok & (tick == first)), ("later", ok & (tick != first))]:
            for t in [16, 8, 1]:
                mask = (lag == t) & np.repeat(subset[ok], 3)
                rows.append(
                    dict(
                        group=name,
                        lag=t,
                        total=sum(subset)
                        if name == "all"
                        else sum((tick == first) if name == "first" else (tick != first)),
                        cached=sum(mask),
                        same_tick_shot=sum(subset & (tick == last)),
                        geometry_blocked=sum(mask & ~geom),
                        smoke=sum(mask & geom & fog),
                        flash=sum(mask & geom & ~fog & flash),
                        clear=sum(mask & clear),
                        aligned_clear=sum(mask & clear & aligned),
                        after_landmark=sum(mask & (np.repeat(stamp[u][ok], 3) - lag > 32)),
                    )
                )
        table = pd.DataFrame(rows)
        table.loc[table.group == "all", "total"] = len(u)
        assert (table[["geometry_blocked", "smoke", "flash", "clear"]].sum(axis=1) == table.cached).all()
        print(table.to_string(index=False))
        table.to_csv(OUT / "worldrelaypeekblocker16_counts.csv", index=False)


if __name__ == "__main__":
    audit = Blockers()
    y, stamp = run(audit, "split", ("base", "swap"), "worldrelaypeekblocker16", landmark=32)
    audit.audit(y, stamp)
    old = pd.read_csv(Path(__file__).parent / "development/worldrelaypeeklandmark16_scores.csv")
    new = pd.read_csv(OUT / "worldrelaypeekblocker16_scores.csv")
    np.testing.assert_allclose(new.query("ref=='base'").baseline, old.query("ref=='role'").brier, atol=1e-7)
