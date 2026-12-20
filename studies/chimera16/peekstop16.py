"""Own movement and aim settling over consecutive half seconds ending at cutoff.

Columns are final XY speed, speed drop from the prior peak, fast-to-slow
transition, final angular change, fall from peak angular change, absolute
lateral speed, lateral speed drop and slowing with steady aim. Speeds use
game units per second and angles use degrees per 125 ms. These descriptive
thresholds do not establish accuracy, intent or a counter-strafe input.
"""

import numpy as np
from history16 import OUT


def summarize(x):
    # Missing intermediate demo samples are zero-filled. Mask the entire block.
    valid = (x[:, :, 5] > 0).all(1)
    velocity = np.diff(x[:, :, :2], axis=1) * 8
    speed = np.linalg.norm(velocity, axis=2)
    yaw, pitch = np.deg2rad(x[:, :, 3:5].astype(float)).transpose(2, 0, 1)
    lateral = np.abs(velocity[:, :, 1] * np.cos(yaw[:, 1:]) - velocity[:, :, 0] * np.sin(yaw[:, 1:]))
    axis = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], axis=2)
    turn = np.rad2deg(np.arccos((axis[:, :-1] * axis[:, 1:]).sum(2).clip(-1, 1)))

    def drop(z):
        return z[:, :-1].max(1) - z[:, -1]

    slowed = (speed[:, :-1].max(1) >= 120) & (speed[:, -1] < 60)
    return (
        valid[:, None]
        * np.c_[
            speed[:, -1],
            drop(speed),
            slowed,
            turn[:, -1],
            drop(turn),
            lateral[:, -1],
            drop(lateral),
            slowed & (turn[:, -1] < 2),
        ]
    )


def features(r, j):
    """Use the same four velocity intervals for each window, shifted by four samples."""
    r, j = np.asarray(r), np.asarray(j)
    pose = np.load(OUT / "finepose-local.npy", mmap_mode="r")
    assert r.ndim == 1 and r.shape == j.shape
    assert ((r >= 0) & (r < len(pose)) & (j >= 0) & (j < 10)).all()
    x = pose[r, -9:, j]
    assert (x[:, ::4, 5] > 0).all()
    out = dict(stop=summarize(x[:, -5:]), lag=summarize(x[:, :5]))
    assert all(v.shape == (len(r), 8) and np.isfinite(v).all() for v in out.values())
    return out


if __name__ == "__main__":
    from history16 import development, load_forecasts

    d, h, _, _ = development()
    r, j = np.where(h[:, -1, :, 5] > 0)
    z = features(r, j)
    n = len(load_forecasts()[0])
    for name, v in z.items():
        print(name, v.shape, "scored, slowed, settled", (r < n).sum(), v[r < n, 2].sum(), v[r < n, 7].sum())
        assert (v[:, 5] <= v[:, 0] + 1e-4).all()
        assert (v[:, 7] <= v[:, 2]).all()
    x = np.zeros((1, 5, 6))
    x[:, :, 5] = 100
    x[0, :, 1] = [0, 25, 50, 75, 75]
    x[0, :, 3] = [0, 0, 0, 359, 0]
    np.testing.assert_allclose(summarize(x)[0], [0, 200, 1, 1, 0, 0, 200, 1], atol=1e-7)
