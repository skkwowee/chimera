"""Spectator test of T geometry to the bomb, with static rays and gaze controls."""

from pathlib import Path

import numpy as np
from crocoiteeuclaseheddlefield16 import axis, project, unit
from crocoiteeuclaseshuttlelaw16 import data, heddle, read, store, weave
from crocoiteeuclasewarpsample16 import store as warp
from sight16 import TriangleMesh, clear, rtcore_scene


def main():
    b, d, src, n, *_ = data()
    h = read("data", weave)
    g = read("grid", heddle)
    bomb = np.vstack([n["bomb"], read("expand", warp)["bomb"]])
    x = h["x"][:, :, :5]
    eye = x[:, -1, :, 2:5].copy()
    eye[:, :, 2] += 64 - 18 * x[:, -1, :, 7]
    live = g["live"][:, :5]
    dest = bomb + [0, 0, 45]
    line = np.zeros_like(live)
    for name, ix in d.iloc[h["r"]].groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        r, j = np.where(live[ix])
        i = ix[r]
        line[i, j] = clear(scene, eye[i, j], dest[i]) | clear(scene, eye[i, j], dest[i] + [0, 0, 19])
        del mesh, scene, tri
    direction = unit(dest[:, None] - eye)

    def focus(z):
        return np.exp(-project(z, direction) / 15) * live * (1 - h["flash0"][:, :5] / 2).clip(0, 1)

    gaze = axis(x[:, -1])
    now = focus(gaze)
    old = focus(axis(x[:, 0]))
    fake = focus(gaze[:, :, [1, 0, 2]] * [-1, 1, 1])
    print("reads clear, focused", line.any(1).sum(), ((now * line).max(1) > 0.5).sum())

    def summary(z):
        return np.c_[z.max(1), (z * line).max(1)]

    np.savez(store("watch"), line=line, now=summary(now), old=summary(old), fake=summary(fake))


if __name__ == "__main__":
    main()
