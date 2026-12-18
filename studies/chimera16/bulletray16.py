"""Potential shot alignment to living enemies from the latest recorded weapon event."""

from pathlib import Path

import numpy as np
from history16 import OUT, development
from mutual16 import I, J
from sight16 import TriangleMesh, clear, rtcore_scene


def main():
    d, h, _, _ = development()
    gun = np.load(OUT / "bulletpose-local.npy")
    hit = np.load(OUT / "spraypast-local.npy")
    fine = np.load(OUT / "finepose-local.npy", mmap_mode="r")
    age = np.load(OUT / "fireclock-local.npz")["age"]
    live = h[:, -1, :, 5] > 0
    r, e = np.where((gun[:, I, 0] > 0) & (gun[:, I, 0] == age[:, I] + 1) & live[:, I] & live[:, J])
    i, j = I[e], J[e]
    z = gun[r, i]
    lag = z[:, 0].astype(int) - 1
    t = 15 - lag // 8
    u = fine[r, t, j]
    ok = (u[:, 5] > 0) & (fine[r, t, i, 5] > 0)
    body = u[:, :3].copy()
    body[:, 2] += 45 - 14 * h[r, t // 4 + 12, j, 11]
    src = z[:, 1:4]
    rel = body - src
    dist = np.linalg.norm(rel, axis=1)
    before = fine[r, t, i]
    connected = (hit[r, i, 0] == z[:, 0]) & (hit[r, i, 1] == j)
    rays = []
    for pitch, yaw in [(z[:, 4], z[:, 5]), (before[:, 4], before[:, 3])]:
        p, y = np.deg2rad(pitch), np.deg2rad(yaw)
        axis = np.c_[np.cos(p) * np.cos(y), np.cos(p) * np.sin(y), -np.sin(p)]
        along = (rel * axis).sum(1)
        end = src + along.clip(min=0.1)[:, None] * axis
        offset = np.linalg.norm(body - end, axis=1)
        angle = np.rad2deg(np.arccos((along / dist.clip(min=1)).clip(-1, 1)))
        rays.append((end, offset, angle, along > 0))
    openray = np.zeros((len(r), 3), bool)
    for name, ix in d.iloc[r].groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        for k, point in enumerate([body, rays[0][0], rays[1][0]]):
            openray[ix, k] = clear(scene, src[ix], point[ix])
        del mesh, scene, tri

    def features(k):
        _, offset, angle, front = rays[k]
        unobstructed = openray[:, k + 1] & front
        narrow = np.exp(-offset / 40)
        align = np.exp(-angle / 8)
        return np.c_[
            align,
            narrow,
            narrow * unobstructed,
            align * openray[:, 0],
            align * np.exp(-lag / 32),
            narrow * (~connected),
            align * np.exp(-z[:, 7] * 20),
        ]

    def change(b, c):
        old = fine[r, b, j]
        new = fine[r, c, j]
        theta = np.rad2deg(np.arctan2(-rel[:, 1], -rel[:, 0]))
        gain = (abs((old[:, 3] - theta + 180) % 360 - 180) - abs((new[:, 3] - theta + 180) % 360 - 180)) / 90
        shift = new[:, :2] - old[:, :2]
        direction = rel[:, :2] / np.linalg.norm(rel[:, :2], axis=1, keepdims=True).clip(min=1)
        radial = (shift * direction).sum(1)
        side = abs(shift[:, 0] * direction[:, 1] - shift[:, 1] * direction[:, 0])
        return np.c_[gain, radial / 125, side / 125, np.linalg.norm(shift, axis=1) / 125].clip(-1, 1)

    eligible = (lag >= 32) & (lag < 96) & (fine[r, (t - 4).clip(min=0), j, 5] > 0)
    post = change(t + 1, (t + 5).clip(max=16))
    pre = change((t - 4).clip(min=0), t)
    weight = features(0)[:, 0] * eligible * ~connected
    meta = np.c_[
        connected,
        openray[:, 0],
        np.exp(-dist / 800),
        z[:, 7].clip(max=0.2) * 5,
        z[:, 8].clip(max=0.01) * 100,
        z[:, 9] / 30,
        z[:, 10] / 35,
        z[:, 14] == 9,
    ]
    out = dict(
        r=r,
        e=e,
        ok=ok,
        meta=meta,
        shot=features(0),
        pose=features(1),
        pre=pre * weight[:, None],
        post=post * weight[:, None],
        angle=rays[0][2],
        offset=rays[0][1],
        clear=openray[:, 1] & rays[0][3],
        lag=lag,
    )
    assert all(np.isfinite(v).all() for v in out.values())
    np.savez(OUT / "bulletray-local.npz", **out)


if __name__ == "__main__":
    main()
