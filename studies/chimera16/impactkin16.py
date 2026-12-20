"""Helper and shooter kinematics strictly before a known firearm impact.

Coarse samples precede the event by 1..32 ticks and fine by 1..8.
Only coarse samples have reconstructed visibility. Aim is a pose proxy.
Candidate helpers alive at the coarse sample can die before the fine one.
This is conditional on known impact roles, not a forecast of victim identity.
"""

import numpy as np
from history16 import OUT


def features(d, h, r, j, k, src, age):
    r, j, k, src, age = [np.asarray(v, dtype=int) for v in (r, j, k, src, age)]
    assert len(d) == len(h) and r.ndim == 1 and all(v.shape == r.shape for v in (j, k, src, age))
    assert ((age >= 33) & (age <= 96) & (j != k) & (j // 5 == k // 5) & (src // 5 != j // 5)).all()

    def index(step):
        lag = (age // step + 1) * step
        assert ((lag > age) & (lag <= age + step)).all()
        return 16 - lag // step

    t = index(32)
    u = index(8)
    assert (u >= 1).all()
    assert (h[r, t, k, 5] > 0).all()
    with np.load(OUT / "pastview-local.npz") as z:
        view = z["possible"]
        visible = np.c_[
            view[r, t - 8, k, src],
            view[r, t - 8, src, k],
            view[r, t - 9, k, src],
            view[r, t - 9, src, k],
            z["smoke"][r, t - 8, k, src],
            z["flash"][r, t - 8, k] > 0,
        ]

    def angle(a, b):
        delta = b[:, :3] - a[:, :3]
        yaw, pitch = np.deg2rad(a[:, 3:5]).T
        axis = np.c_[np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)]
        cosine = (delta * axis).sum(1) / np.linalg.norm(delta, axis=1).clip(min=1)
        return np.rad2deg(np.arccos(cosine.clip(-1, 1)))

    def pose(data, q, step):
        x = data[r, q, k, :6]
        y = data[r, q, src, :6]
        victim = data[r, q, j, :6]
        old = data[r, q - 1, k, :6]
        before = data[r, q - 1, src, :6]
        active = (x[:, 5] > 0) & (y[:, 5] > 0)
        error = angle(x, y)
        prev = angle(old, before)
        align = np.exp(-error / 10)
        back = np.exp(-angle(y, x) / 10)
        gap = np.linalg.norm(x[:, :3] - y[:, :3], axis=1)
        assist = np.linalg.norm(x[:, :3] - victim[:, :3], axis=1)
        speed = np.linalg.norm(x[:, :2] - old[:, :2], axis=1) * 64 / step
        target_speed = np.linalg.norm(y[:, :2] - before[:, :2], axis=1) * 64 / step
        turn = abs((x[:, 3] - old[:, 3] + 180) % 360 - 180)
        z = np.c_[
            np.exp(-gap / 800),
            np.exp(-assist / 800),
            error / 90,
            align,
            back,
            speed / 250,
            target_speed / 250,
            turn / 45,
            (prev - error) / 45,
            (prev - angle(x, before)) / 45,
            align * (speed < 70),
        ]
        return np.c_[active, np.where(active[:, None], z, 0)]

    coarse = np.c_[visible, pose(h, t, 32)]
    fine = np.load(OUT / "finepose-local.npy", mmap_mode="r")
    new = pose(fine, u, 8)
    result = dict(coarse=coarse, fine=np.c_[coarse, new, new[:, 4] * visible[:, 0]])
    assert np.isfinite(result["fine"]).all()
    return result


if __name__ == "__main__":
    from history16 import development

    d, h, _, _ = development()
    e = np.load(OUT / "retaliate-local.npz")["event"]
    r, j = np.where((e[..., 0] > 0) & (e[..., 5] == 0))
    age, src = e[r, j, :2].T
    slots = np.arange(10)
    a, k = np.where((h[r, 15 - age // 32, :, 5] > 0) & (slots // 5 == j[:, None] // 5) & (slots != j[:, None]))
    z = features(d, h, r[a], j[a], k, src[a], age[a])
    print({name: v.shape for name, v in z.items()})
    same = age[a] // 8 == 4 * (age[a] // 32) + 3
    assert same.any()
    print("same sample", same.sum(), "inactive fine", (z["fine"][:, 18] == 0).sum())
    np.testing.assert_allclose(z["coarse"][same, 7:9], z["fine"][same, 19:21], atol=1e-4)
