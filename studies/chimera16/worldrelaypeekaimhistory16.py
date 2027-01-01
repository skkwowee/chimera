"""Does preceding alignment add information beyond final aim and movement?"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from recoverfield16 import degrees, rays
from worldrelaypeeklandmark16 import design_by_helper
from worldrelaypeekrespond16 import OUT, run


class AimHistory:
    def __call__(self, d, i, j, lead, live, log, actual, b, z):
        n = len(d)
        poses = np.empty((n, 4, 10, 15), np.float32)
        for (series, demo), g in d.groupby(["series", "demo"]):
            with np.load(Path(os.environ["BRAUNITE_CACHE"]) / "crocoitefeed" / f"{series}_{demo}.npz") as f:
                ids = g.row.to_numpy()
                np.testing.assert_array_equal(f["t"][ids], g.tick)
                poses[g.index] = f["x"][ids, 5:9]
        assert ((poses[:, :, :, 5] > 0) | ~live[:, None]).all()
        x = poses.reshape(-1, 10, 15)
        frame = d.iloc[np.repeat(np.arange(n), 4)].reset_index(drop=True)
        wall, smoke = rays(frame, x, frame.age.to_numpy() + np.tile([8, 16, 24, 32], n) / 64)
        clear = (wall & ~smoke & (x[:, :, 14, None] < 0.1)).reshape(n, 4, 10, 10)
        r = np.arange(n)[:, None]
        angles = poses[:, :, :, 3:5]
        end = angles[:, 3:4]
        peer = rotate(live)
        delta = (angles - end + 180) % 360 - 180
        swapped = end + delta[np.arange(n)[:, None, None], np.arange(4)[None, :, None], peer[:, None, :]]
        swapped[:, :3, :, 1] = np.clip(swapped[:, :3, :, 1], -89, 89)

        def error(a):
            p = poses.copy()
            p[:, :, :, 3:5] = a
            return degrees(p.reshape(-1, 10, 15)).reshape(n, 4, 10, 10)

        err = error(angles)
        aim = np.exp(-err[:, -1] / 20)
        base = design_by_helper(z, i, j, r, actual[1], aim, aim, clear[:, -1])

        def select(v, u, w):
            return v.transpose(0, 2, 3, 1)[r, u, w]

        self.helper = actual[1] & live[r, i] & live[r, j]
        self.lines = select(clear, i, j)
        self.err = select(err, i, j)

        def design(e, split=True):
            np.testing.assert_allclose(e[:, -1], err[:, -1], atol=1e-5)
            cols = []
            for u, v in [(i, j), (j, i)]:
                value = np.exp(-select(e, u, v)[:, :, :3] / 20)
                seen = select(clear, u, v)[:, :, :3]
                cols.extend([value.mean(2), value.min(2)])
                if split:
                    cols.extend([seen.mean(2), (value * seen).mean(2)])
            extra = np.pad(np.stack(cols, 2), ((0, 0), (0, 1), (0, 0)))
            return np.concatenate([base[:, :, :-2], extra, base[:, :, -2:]], 2)

        return dict(
            base=base,
            history=design(err),
            plain=design(err, False),
            held=design(error(end)),
            swap=design(error(swapped)),
        )

    def report(self, y):
        truth = np.eye(41, dtype=bool)[y, :40]
        near = self.err < 10
        rows = []
        for name, subset in [
            ("blocked_all", ~self.lines.any(2)),
            ("opened", ~self.lines[:, :, 0] & self.lines[:, :, -1]),
            ("other", self.lines[:, :, 0] | (self.lines.any(2) & ~self.lines[:, :, -1])),
        ]:
            for label, group in [
                ("maintained", near.all(2)),
                ("late", near[:, :, -1] & ~near.all(2)),
                ("off", ~near[:, :, -1]),
            ]:
                mask = subset & group & self.helper
                rows.append(dict(lane=name, alignment=label, candidates=mask.sum(), hits=(mask & truth).sum()))
        table = pd.DataFrame(rows)
        assert table.candidates.sum() == self.helper.sum() and table.hits.sum() == 37
        print(table.to_string(index=False))
        table.to_csv(OUT / "worldrelaypeekaimhistory16_counts.csv", index=False)


if __name__ == "__main__":
    audit = AimHistory()
    y, _ = run(audit, "history", ("base", "plain", "held", "swap"), "worldrelaypeekaimhistory16", landmark=32)
    audit.report(y)
    old = pd.read_csv(Path(__file__).parent / "development/worldrelaypeeklandmark16_scores.csv")
    new = pd.read_csv(OUT / "worldrelaypeekaimhistory16_scores.csv")
    np.testing.assert_allclose(new.query("ref=='base'").baseline, old.query("ref=='role'").brier, atol=1e-7)
