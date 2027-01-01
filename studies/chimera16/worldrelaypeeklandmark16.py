"""At 500 ms, forecast unresolved second exchanges using post-damage rotations."""

import os
from pathlib import Path

import numpy as np
from recoverfield16 import degrees, rays
from worldrelaypeekrespond16 import rotate, run


def refresh(d, i, j, lead, live, log, actual, b, z):
    n = len(d)
    r = np.arange(n)[:, None]
    offset = (lead + 7) // 8 * 8
    assert ((lead <= offset) & (offset <= 32)).all()
    x = np.empty((n, 10, 15), np.float32)
    old = np.empty_like(x)
    for (series, demo), g in d.groupby(["series", "demo"]):
        ids = g.row.to_numpy()
        with np.load(Path(os.environ["BRAUNITE_CACHE"]) / "crocoitefeed" / f"{series}_{demo}.npz") as data:
            np.testing.assert_array_equal(data["t"][ids], g.tick)
            assert (data["remaining"][ids] > 32).all()
            poses = data["x"]
            x[g.index] = poses[ids, 8]
            old[g.index] = poses[ids, 4 + offset[g.index] // 8]
    assert (((x[:, :, 5] > 0) & (old[:, :, 5] > 0)) | ~live).all()
    print("ticks available for turns", np.unique(32 - offset, return_counts=True))
    wall, smoke = rays(d, x, d.age.to_numpy() + 0.5)
    clear = wall & ~smoke & (x[:, :, 14, None] < 0.1)
    before = old[:, :, 3:5]
    change = (x[:, :, 3:5] - before + 180) % 360 - 180
    peer = rotate(live)

    def align(angles):
        pose = x.copy()
        pose[:, :, 3:5] = angles
        return np.exp(-degrees(pose) / 20)

    frozen = align(before)
    current = align(x[:, :, 3:5])
    swap = align(before + change[r, peer])
    np.testing.assert_allclose(current[offset == 32], frozen[offset == 32])

    def design(aim, detail=False):
        cols = []
        for u, v in [(i, j), (j, i)]:
            sight = clear[r, u, v]
            value = aim[r, u, v]
            cols.extend([sight, value, sight * value])
            if detail:
                delta = value - frozen[r, u, v]
                cols.extend([delta, delta * actual[1], delta * sight])
        extra = np.pad(np.stack(cols, 2), ((0, 0), (0, 1), (0, 0)))
        return np.concatenate([z[:, :, :-2], extra, z[:, :, -2:]], 2)

    helper = actual[1]
    return dict(
        role=z,
        current=design(current),
        frozen=design(frozen),
        swap=design(swap),
        detail=design(current, True),
        helper_frozen=design_by_helper(z, i, j, r, helper, current, frozen, clear),
    )


def design_by_helper(z, i, j, r, helper, current, frozen, clear):
    # Freeze only a potential helper's alignment to the original attacker.
    gate = np.zeros_like(clear)
    gate[r, i, j] = helper
    align = np.where(gate, frozen, current)
    cols = []
    for u, v in [(i, j), (j, i)]:
        sight = clear[r, u, v]
        value = align[r, u, v]
        cols.extend([sight, value, sight * value])
    extra = np.pad(np.stack(cols, 2), ((0, 0), (0, 1), (0, 0)))
    return np.concatenate([z[:, :, :-2], extra, z[:, :, -2:]], 2)


if __name__ == "__main__":
    run(
        refresh,
        "current",
        ("role", "frozen", "swap", "detail", "helper_frozen"),
        "worldrelaypeeklandmark16",
        landmark=32,
    )
