"""Projected crosshair miss distance in world units at head and torso heights."""

import numpy as np
from crocoiteeuclasenovadata16 import OUT, RAY, load

FILE = OUT / "crocoiteeuclasenovaaim-local.npz"


def main():
    b, z, _, _ = load()
    s = b["s"]
    x = z["x"][s, 4]
    n = np.arange(len(s))[:, None, None]
    i = np.arange(10)[:, None]
    j = 5 * (1 - i // 5) + np.arange(5)
    live = b["mask"]
    clear = x[:, :, 14, None] <= 0
    motion = (x[:, :, :3] - z["x"][s, 3, :, :3]) * 8
    motion[:, :, 2] = 0
    motion *= np.minimum(1, 33 / np.linalg.norm(motion, axis=2, keepdims=True).clip(1))
    with np.load(RAY) as f:
        ray = f["instant"][..., 0]

    def project(aim, step, vis):
        pos = x[:, :, :3] + step * motion
        eye = pos.copy()
        eye[..., 2] += 64 - 18 * x[..., 11]
        yaw, pitch = np.deg2rad(aim[..., 3:5]).transpose(2, 0, 1)
        direction = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], -1)[
            :, :, None, :
        ]
        out = []
        for height, duck, width in ((64, 18, 7), (45, 14, 15), (34, 9, 24)):
            body = pos.copy()
            body[..., 2] += height - duck * x[..., 11]
            delta = body[:, j] - eye[:, :, None, :]
            travel = (delta * direction).sum(3, keepdims=True).clip(0)
            miss = np.linalg.norm(delta - travel * direction, axis=3)
            near = np.exp(-miss / width) * live * vis * clear
            out.extend([near[:, j, i % 5], near])
        return np.stack(out, -1)

    view = z["view"][s, 3][n, i, j]
    out = {}
    for name, pose, step in [("sight", x, 1), ("held", x, 0), ("lagged", z["x"][s, 1], 1)]:
        v = np.concatenate([project(pose, 0, view), project(pose, step, ray)], -1)
        assert not v[~live].any()
        out[name] = v.astype("f")
        print(name, v.mean())
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
