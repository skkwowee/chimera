"""At tick 32 project future lines and separately audit the observed tick 64 poses."""

from pathlib import Path

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from recoverfield16 import degrees, rays
from worldrelaypeeklanes16 import OUT, Lanes, run


class Opening(Lanes):
    def __call__(self, d, i, j, lead, live, log, actual, b, z):
        base = super().__call__(d, i, j, lead, live, log, actual, b, z)["current"]
        with np.load(OUT / "exactgrid-local.npz") as f:
            ids = pd.Index(f["r"]).get_indexer(d.key)
            assert (ids >= 0).all()
            for field, values in [("tick", d.tick), ("killer", d.k), ("victim", d.v)]:
                np.testing.assert_array_equal(f[field][ids], values)
            np.testing.assert_array_equal(f["offsets"][[8, 9, 10]], [16, 32, 64])
            old, x, self.later = f["x"][ids, 8:11].transpose(1, 0, 2, 3)
            self.present = f["present"][ids, 10].astype(bool)
            assert (f["remaining"][ids] >= 64).all()
        np.testing.assert_array_equal(x[:, :, 5] > 0, live)
        self.info = d, i, j, log
        n = len(d)
        r = np.arange(n)[:, None]
        v = x[:, :, :3] - old[:, :, :3]
        v[:, :, 2] = 0
        v *= np.minimum(1, 65 / np.linalg.norm(v, axis=2, keepdims=True).clip(min=1))
        peer = rotate(live)
        shifts = np.stack([v, 2 * v, -v, -2 * v, v[r, peer], 2 * v[r, peer]], 1)
        future = np.repeat(x[:, None], 6, axis=1)
        future[:, :, :, :3] += shifts
        frame = d.iloc[np.repeat(np.arange(n), 6)].reset_index(drop=True)
        wall, smoke = rays(frame, future.reshape(-1, 10, 15), frame.age.to_numpy() + 0.5)
        clear = (wall & ~smoke).reshape(n, 6, 10, 10) & (x[:, None, :, 14, None] < 0.1)
        align = np.exp(-degrees(x) / 20)
        results = dict(base=base)
        self.forecasts = {}
        for name, h in [("forward", 0), ("reverse", 2), ("swap", 4)]:
            path = clear[:, h] | clear[:, h + 1]
            self.forecasts[name] = path[r, i, j]
            cols = []
            for a, c in [(i, j), (j, i)]:
                flag = path[r, a, c]
                cols.extend([flag, flag * align[r, a, c]])
            extra = np.pad(np.stack(cols, 2), ((0, 0), (0, 1), (0, 0)))
            results[name] = np.concatenate([base[:, :, :-2], extra, base[:, :, -2:]], 2)
        return results

    def audit(self, y, stamp):
        d, i, j, log = self.info
        x = self.later
        r = np.arange(len(d))[:, None]
        wall, smoke = rays(d, x, d.age.to_numpy() + 1)
        alive = self.present & (x[:, :, 5] > 0)
        valid = alive[r, i] & alive[r, j]
        clear = (wall & ~smoke & (x[:, :, 14, None] < 0.1))[r, i, j]
        selected = self.groups["blocked"]
        truth = np.eye(41, dtype=bool)[y, :40] & selected
        assert truth.sum() == 26
        shot = np.full((len(d), 10), 999)
        for u, row in enumerate(d.itertuples()):
            lo, hi = np.searchsorted(log[:, 0], [row.key, row.key + 1])
            _, t, a, _, gun, kind, _ = log[lo:hi].T
            dt = t - row.tick
            take = (kind == 2) & (gun == 1) & (a >= 0) & (a < 10) & (dt > 32) & (dt <= 128)
            np.minimum.at(shot[u], a[take].astype(int), dt[take])
        rows = []
        for group, mask in [
            ("blocked", selected),
            ("early_hit", truth & (stamp[:, None] <= 64)),
            ("later_hit", truth & (stamp[:, None] > 64)),
        ]:
            seen = mask & valid & clear
            rows.append(
                dict(
                    group=group,
                    n=mask.sum(),
                    live=(mask & valid).sum(),
                    clear=seen.sum(),
                    clear_before_first_shot=(seen & (shot[r, i] > 64) & (shot[r, i] <= 128)).sum(),
                    **{name: (mask & flag).sum() for name, flag in self.forecasts.items()},
                )
            )
        table = pd.DataFrame(rows)
        print(table.to_string(index=False))
        table.to_csv(OUT / "worldrelaypeekopen64_counts.csv", index=False)


if __name__ == "__main__":
    opening = Opening()
    y, stamp = run(opening, "forward", ("base", "reverse", "swap"), "worldrelaypeekopen64", landmark=32)
    opening.audit(y, stamp)
    old = pd.read_csv(Path(__file__).parent / "development/worldrelaypeeklandmark16_scores.csv")
    new = pd.read_csv(OUT / "worldrelaypeekopen64_scores.csv")
    np.testing.assert_allclose(new.query("ref=='base'").baseline, old.query("ref=='role'").brier, atol=1e-7)
