"""Separate updated sightlines, motion and view rotation at first gun damage."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from recoverfield16 import degrees, rays
from worldrelaypeekrespond16 import OUT, rotate, run


def refresh(d, i, j, lead, live, log, actual, b, z):
    n = len(d)
    r = np.arange(n)[:, None]
    offset = lead // 8 * 8
    assert ((lead - offset >= 0) & (lead - offset < 8)).all()
    x = np.empty((n, 10, 15), np.float32)
    old = np.empty_like(x)
    for (series, demo), g in d.groupby(["series", "demo"]):
        ids = g.row.to_numpy()
        with np.load(Path(os.environ["BRAUNITE_CACHE"]) / "crocoitefeed" / f"{series}_{demo}.npz") as data:
            np.testing.assert_array_equal(data["t"][ids], g.tick)
            poses = data["x"]
            x[g.index] = poses[ids, 4 + offset[g.index] // 8]
            old[g.index] = poses[ids, 4]
    assert (((x[:, :, 5] > 0) & (old[:, :, 5] > 0)) | ~live).all()
    wall, smoke = rays(d, x, d.age.to_numpy() + offset / 64)
    clear = wall & ~smoke & (x[:, :, 14, None] < 0.1)
    peer = rotate(live)

    def alignment(pose, angles):
        copy = pose.copy()
        copy[:, :, 3:5] = angles
        return np.exp(-degrees(copy) / 20)

    before = old[:, :, 3:5]
    after = x[:, :, 3:5]
    current = alignment(x, after)
    frozen = alignment(x, before)
    turned = alignment(old, after)
    initial = alignment(old, before)
    delta = (after - before + 180) % 360 - 180
    swapped = alignment(x, before + delta[r, peer])
    np.testing.assert_allclose(current[offset == 0], initial[offset == 0])

    def add(cols):
        extra = np.pad(np.stack(cols, 2), ((0, 0), (0, 1), (0, 0)))
        return np.concatenate([z[:, :, :-2], extra, z[:, :, -2:]], 2)

    def design(aim, indices=(0, 1), sight=True, change=False):
        cols = []
        for h, (a, c) in enumerate([(i, j), (j, i)]):
            visible = clear[r, a, c]
            if sight:
                cols.append(visible)
            if aim is not None and h in indices:
                align = aim[r, a, c]
                cols.append(align)
                if sight:
                    cols.append(align * visible)
                if change:
                    turn = (current - frozen)[r, a, c]
                    motion = (frozen - initial)[r, a, c]
                    interaction = turn - (turned - initial)[r, a, c]
                    cols.extend([turn, motion, interaction, turn * actual[1], turn * visible])
        return add(cols)

    return dict(
        role=z,
        sight=design(None),
        aim=design(current, sight=False),
        geometry=design(current),
        frozen=design(frozen),
        turn=design(turned),
        swap=design(swapped),
        shooter=design(current, (0,)),
        target=design(current, (1,)),
        change=design(current, change=True),
    )


if __name__ == "__main__":
    run(
        refresh,
        "geometry",
        ("role", "sight", "aim", "frozen", "turn", "swap", "shooter", "target", "change"),
        "worldrelaypeekturn16",
    )
    old = pd.read_csv(Path(__file__).parent / "development/worldrelaypeekrefresh16_scores.csv")
    new = pd.read_csv(OUT / "worldrelaypeekturn16_scores.csv")
    np.testing.assert_allclose(new.query("ref=='role'").brier, old.query("ref=='geometry'").baseline, atol=1e-7)
