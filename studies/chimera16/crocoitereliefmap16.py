"""Trace onset-fixed aim points from the shooter clock. Side bearings and
multiple depths share the same map, smoke, teammate poses and view clocks."""

from pathlib import Path

import numpy as np
import pandas as pd
from crocoiteonairpair16 import at
from crocoiteonairray16 import OUT, ROOT, TriangleMesh, clear, clouds, development, eye, obscured, read, rtcore_scene

FILE = ROOT.parent / "crocoitereliefmap-lines-local.npz"
TIMES = np.array([0, 16, 24, 32, 48])
YAW = np.array([0, -30, 30, 0, 0], "f")
DEPTH = np.array([600, 600, 600, 300, 900], "f")


def forward(x, offset=0):
    yaw = np.deg2rad(x[..., 3] + offset)
    pitch = np.deg2rad(x[..., 4]) + 0 * yaw
    return np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], -1).astype("f")


def angles(d, v):
    c = (v * d).sum(-1) / np.linalg.norm(d, axis=-1).clip(1e-6)
    return np.rad2deg(np.arccos(c.clip(-1, 1)))


def main():
    z = read()
    d = development()[0]
    x = at(z, 0)
    r, u = np.where((x[:, :, 5] > 0) & (x[:, :, 14] <= 0))
    meta = d.iloc[np.tile(z["r"], len(TIMES))].reset_index(drop=True)
    meta["seconds"] = (np.tile(z["t"] - z["start"], len(TIMES)) + np.repeat(TIMES, len(x))) / 64
    fog = clouds(meta)
    shape = (len(r), len(YAW))
    length = np.zeros(shape, "f")
    point = np.zeros((*shape, 3), "f")
    ok = np.zeros((*shape, len(TIMES), 5), bool)
    ally = (u // 5)[:, None] * 5 + (u[:, None] + np.arange(5)) % 5
    assert (ally[:, 0] == u).all()
    for name, ix in d.iloc[z["r"][r]].reset_index(drop=True).groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        for lo in range(0, len(ix), 2000):
            j = ix[lo : lo + 2000]
            h = x[r[j], u[j]]
            src = np.repeat(eye(h), len(YAW), 0)
            axis = forward(h[:, None, :], YAW).reshape(-1, 3)
            depth = scene.run(np.ascontiguousarray(src), np.ascontiguousarray(axis), query="DISTANCE")
            distance = np.minimum(np.tile(DEPTH, len(j)), (depth - 16).clip(0))
            dst = src + axis * distance[:, None]
            length[j] = distance.reshape(-1, len(YAW))
            point[j] = dst.reshape(-1, len(YAW), 3)
            for ti, t in enumerate(TIMES):
                pose = at(z, t)[r[j, None], ally[j]]
                starts = eye(pose)
                delta = point[j, :, None, :] - starts[:, None, :, :]
                # Cast only where a live player has a plausible bearing or
                # where the frozen-angle control would say so.
                old = x[r[j, None], ally[j]]
                angle = angles(delta, forward(pose)[:, None])
                prior = angles(delta, forward(old)[:, None])
                relevant = (np.minimum(angle, prior) <= 30) | (np.arange(5) == 0)
                valid = (
                    (pose[:, :, 5] > 0)
                    & (t <= z["remaining"][r[j], None])
                    & (z["t"][r[j], None] + t < z["plant"][r[j], None])
                )
                b, c, k = np.where(relevant & valid[:, None, :] & (length[j, :, None] >= 100))
                a = starts[b, k]
                end = point[j[b], c]
                row = r[j[b]] + ti * len(x)
                ok[j[b], c, ti, k] = clear(scene, a, end) & ~obscured(fog, row, a, end)
        del mesh, scene, tri
        print(name, len(ix), flush=True)
    np.savez(FILE, r=r, u=u, ally=ally, point=point, length=length, ok=ok)
    rows = []
    for j in range(len(YAW)):
        for t, h in enumerate(TIMES):
            rows.append(
                dict(
                    yaw=YAW[j],
                    depth=DEPTH[j],
                    tick=h,
                    n=len(r),
                    long=(length[:, j] >= 200).sum(),
                    original=ok[:, j, t, 0].sum(),
                    possible=ok[:, j, t, 1:].any(1).sum(),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoitereliefmap.csv", index=False)


if __name__ == "__main__":
    main()
