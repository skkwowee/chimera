"""Decompose change in aim error across orientation and both player positions."""

from pathlib import Path

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from recoverfield16 import degrees
from worldrelaypeekaimhistory16 import OUT, AimHistory, run


def parts(old, new, a, b):
    r = np.arange(len(a))[:, None]
    err = []
    for mask in range(8):
        actor = (new if mask & 2 else old)[r, a].copy()
        actor[:, :, 3:5] = (new if mask & 1 else old)[r, a, 3:5]
        target = (new if mask & 4 else old)[r, b]
        pair = np.stack([actor, target], 2).reshape(-1, 2, 15)
        err.append(degrees(pair)[:, 0, 1].reshape(a.shape).astype(float))
    gains = []
    for bit in [1, 2, 4]:
        gains.append(sum((err[m] - err[m | bit]) / (6 if m.bit_count() == 1 else 3) for m in range(8) if not m & bit))
    np.testing.assert_allclose(sum(gains), err[0] - err[7], atol=1e-6)
    return err, gains


class Change(AimHistory):
    def __call__(self, d, i, j, lead, live, log, actual, b, z):
        base = super().__call__(d, i, j, lead, live, log, actual, b, z)["base"]
        with np.load(OUT / "exactgrid-local.npz") as f:
            idx = pd.Index(f["r"]).get_indexer(d.key)
            assert (idx >= 0).all()
            np.testing.assert_array_equal(f["tick"][idx], d.tick)
            np.testing.assert_array_equal(f["offsets"][8:10], [16, 32])
            old, end = f["x"][idx, 8:10].transpose(1, 0, 2, 3)
        self.info = d, i, j, end
        r = np.arange(len(d))[:, None]
        swap = old.copy()
        delta = (old[:, :, 3:5] - end[:, :, 3:5] + 180) % 360 - 180
        swap[:, :, 3:5] = end[:, :, 3:5] + delta[r, rotate(live)]
        swap[:, :, 4] = swap[:, :, 4].clip(-89, 89)

        def design(start, which):
            cols = []
            for a, c in [(i, j), (j, i)]:
                e, g = parts(start, end, a, c)
                if start is old and a is i:
                    np.testing.assert_allclose(e[7], self.err[:, :, -1], atol=0.01)
                cols.extend(np.tanh(g[k] / 10) for k in which)
            extra = np.pad(np.stack(cols, 2), ((0, 0), (0, 1), (0, 0)))
            return np.concatenate([base[:, :, :-2], extra, base[:, :, -2:]], 2)

        return dict(
            base=base,
            full=design(old, [0, 1, 2]),
            motion=design(old, [1, 2]),
            turn=design(old, [0]),
            swap=design(swap, [0, 1, 2]),
        )

    def report(self, y, stamp):
        d, i, j, end = self.info
        u, h = np.where(self.helper & ~self.lines.any(2) & (self.err[:, :, -1] >= 10) & np.eye(41, dtype=bool)[y, :40])
        assert len(u) == 15
        a, b = i[u, h], j[u, h]
        tick = d.tick.to_numpy()[u] + stamp[u]
        with np.load(OUT / "refugegrid-local.npz") as f:
            keys = pd.MultiIndex.from_arrays([f[k] for k in ["r", "tick", "i", "j"]])
            ids = keys.get_indexer(pd.MultiIndex.from_arrays([d.key.to_numpy()[u], tick, a, b]))
            ok = ids >= 0
            assert f["off"][4] == -1
            x = f["x"][ids[ok], 4]
        start = end[u[ok]]
        for pose in [start, x]:
            for who in [a[ok], b[ok]]:
                assert (pose[np.arange(len(x)), who, 5] > 0).all()
        e, g = parts(start, x, a[ok, None], b[ok, None])
        aligned = e[7] < 10
        row = dict(
            total=len(u),
            cached=ok.sum(),
            same_clock=sum(stamp[u[ok]] == 33),
            median_ms=np.median(stamp[u[ok]] - 32) * 1000 / 64,
            aligned=aligned.sum(),
            frozen_angle=(e[6] < 10).sum(),
            turn_only=(e[1] < 10).sum(),
            target_only=(e[4] < 10).sum(),
            needs_turn=(aligned & (e[6] >= 10)).sum(),
            median_start=np.median(e[0]),
            median_end=np.median(e[7]),
        )
        for k, name in enumerate(["angle", "actor", "target"]):
            row[name + "_median_degrees"] = np.median(g[k])
            row[name + "_largest"] = sum(np.argmax(np.stack(g)[:, :, 0], 0) == k)
        print(row)
        pd.DataFrame([row]).to_csv(OUT / "worldrelaypeekaimparts16_counts.csv", index=False)


if __name__ == "__main__":
    audit = Change()
    y, stamp = run(audit, "full", ("base", "motion", "turn", "swap"), "worldrelaypeekaimparts16", landmark=32)
    audit.report(y, stamp)
    old = pd.read_csv(Path(__file__).parent / "development/worldrelaypeeklandmark16_scores.csv")
    new = pd.read_csv(OUT / "worldrelaypeekaimparts16_scores.csv")
    np.testing.assert_allclose(new.query("ref=='base'").baseline, old.query("ref=='role'").brier, atol=1e-7)
