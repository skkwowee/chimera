"""Own movement controls over the last two seconds, sampled at 2 Hz.
Speed is horizontal endpoint displacement per second, not instantaneous
velocity. Thresholds are descriptive bands. No event messages are used.
"""

import numpy as np
from history16 import OUT


def controls(d, h, r, j):
    """Return one row per live (global development index, player slot)."""
    r, j = np.broadcast_arrays(np.asarray(r), np.asarray(j))
    r, j = r.ravel(), j.ravel()
    assert (r >= 0).all() and (r < len(d)).all() and (j >= 0).all() and (j < 10).all()
    x = h[r, -5:, j, :12].astype(np.float32)
    assert (x[:, :, 5] > 0).all()
    ready = np.load(OUT / "readystate-local.npy", mmap_mode="r")[r, :, j]
    item, ammo, reload_flag = ready[:, -1].T
    v = np.diff(x[:, :, :3], axis=1) * 2
    speed = np.linalg.norm(v[:, :, :2], axis=2)
    now = speed[:, -1]
    heading = v[:, :, :2] / speed.clip(min=20)[:, :, None]
    persistence = (heading[:, 1:] * heading[:, :-1]).sum(2)
    yaw = np.deg2rad(x[:, -1, 3])
    face = np.column_stack([np.cos(yaw), np.sin(yaw)])
    align = (heading[:, -1] * face).sum(1)
    turn = (np.diff(x[:, :, 3], axis=1) + 180) % 360 - 180
    vz = v[:, :, 2]
    out = np.column_stack(
        [
            speed / 250,
            now[:, None] >= np.array([15, 70, 120, 160, 210]),
            np.abs(now - speed[:, -2]) / 250,
            persistence[:, -1],
            persistence.mean(1),
            align,
            np.abs(align),
            turn[:, -1] / 180,
            np.abs(turn[:, -1]) / 90,
            np.abs(turn).mean(1) / 90,
            vz[:, -1] / 250,
            np.abs(vz[:, -1]) / 250,
            np.abs(vz).max(1) / 250,
            x[:, -1, 11],
            x[:, :, 11].mean(1),
            x[:, -1, 11] - x[:, -2, 11],
            x[:, -1, 5] / 100,
            (x[:, 0, 5] - x[:, -1, 5]) / 100,
            item[:, None] == np.arange(1, 5),
            (item != ready[:, -2, 0]),
            reload_flag == 1,
            ammo.clip(0, 40) / 40,
            (item >= 4) & (ammo == 0),
            np.abs(np.diff(speed, axis=1)).mean(1) / 250,
            np.linalg.norm(v[:, :, :2].sum(1), axis=1) / speed.sum(1).clip(min=20),
        ]
    ).astype(np.float32)
    assert out.shape == (len(r), 35) and np.isfinite(out).all()
    return out


if __name__ == "__main__":
    from history16 import development
    from plantcall16 import features

    d, h, _, _ = development()
    ix = features(d, h)[0]
    row, j = np.where(h[ix, -1, :, 5] > 0)
    r = ix[row]
    values = controls(d, h, r, j)
    np.testing.assert_array_equal(values[::197], controls(d, h, r[::197], j[::197]))
    print(len(ix), values.shape, values.min(), values.max())
