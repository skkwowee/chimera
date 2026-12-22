"""Kyanite. Anonymous view sectors at every Garnet injury clock.

Take the visible portion of each friendly player's estimated view.
Map anonymous opponents to five broad yaw sectors. Include only flags,
a multiple-contact indicator and friendly movement. Retain no enemy
coordinates, identifiers, aim, state or subsequent poses. Assumes team
sharing. Demo geometry is not verified perception or communication.
"""

import numpy as np
import pandas as pd
from garnetsense16 import OUT
from garnetsense16 import load as source
from history16 import development
from perception16 import frame
from recoverfield16 import rays
from refugegrid16 import read

BANK = OUT / "kyanitebank-local.npz"


def load():
    z = source()
    with np.load(BANK) as f:
        for k in ("r", "tick", "v", "age"):
            np.testing.assert_array_equal(z[k], f[k])
        z.update(dict(f))
    return z


def main():
    z = source()
    d = development()[0]
    b = read()
    key = pd.MultiIndex.from_arrays([b["r"], b["tick"], b["j"]])
    idx = key.get_indexer(pd.MultiIndex.from_arrays([z["r"], z["tick"], z["v"]]))
    assert idx.min() >= 0
    # All four observations are known by each decision clock.
    times = z["age"][:, None] - np.array([32, 16, 8, 0])
    at = np.searchsorted(b["off"], times, side="right") - 1
    assert (b["off"][at] <= times).all()
    np.testing.assert_array_equal(b["off"][at], times)
    x = b["x"][idx[:, None], at]
    raw = x.reshape(-1, 10, 15)
    clock = (z["tick"][:, None] + b["off"][at] - b["start"][idx, None]).ravel() / 64
    wall, smoke = rays(d.iloc[z["r"].repeat(4)].reset_index(drop=True), raw, clock)
    enemy = np.arange(10)[None, :] // 5 != np.arange(10)[:, None] // 5
    view = wall & enemy & frame(raw, raw[:, :, 10] > 0)[1] & (raw[:, :, 14, None] <= 0) & ~smoke
    r, i, j = np.where(view)
    delta = raw[r, j, :2] - raw[r, i, :2]
    yaw = (np.degrees(np.arctan2(delta[:, 1], delta[:, 0])) - raw[r, i, 3] + 180) % 360 - 180
    band = np.searchsorted([-25, -7, 7, 25], yaw)
    strips = np.zeros((len(raw), 10, 6), bool)
    strips[r, i, band] = True
    strips[:, :, 5] = view.sum(2) > 1
    u = np.arange(len(idx))[:, None]
    friend = z["side"][:, None] * 5 + np.arange(5)
    a = strips.reshape(len(idx), 4, 10, 6)[u, :, friend]
    np.testing.assert_array_equal(a[:, :, -1].any(2), z["screen"])
    own = x[u, :, friend]
    turn = np.deg2rad(own[:, :, 1:, 3] - own[:, :, :-1, 3])
    motion = own[:, :, 1:, :3] - own[:, :, :-1, :3]
    speed = np.linalg.norm(motion, axis=3)
    direction = np.deg2rad(own[:, :, :-1, 3])
    along = motion[:, :, :, 0] * np.cos(direction) + motion[:, :, :, 1] * np.sin(direction)
    lateral = motion[:, :, :, 1] * np.cos(direction) - motion[:, :, :, 0] * np.sin(direction)
    v = np.stack([np.sin(turn), np.cos(turn), speed, along, lateral], 3)
    out = {k: z[k] for k in ("r", "tick", "v", "age")}
    out.update(strips=a, drift=v.astype("f"))
    print(len(idx), a.sum((0, 1, 2)), flush=True)
    if BANK.exists():
        with np.load(BANK) as f:
            assert set(f) == set(out)
            for k, p in out.items():
                np.testing.assert_array_equal(f[k], p)
    else:
        np.savez(BANK, **out)


if __name__ == "__main__":
    main()
