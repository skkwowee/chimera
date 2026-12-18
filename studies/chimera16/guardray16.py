"""Potential sight of a hypothetical crouched defuser at the recorded plant position."""

from pathlib import Path

import numpy as np
from history16 import DEST, OUT, development
from perception16 import frame
from sight16 import TriangleMesh, clear, rtcore_scene
from smokerays16 import render


def main():
    d, h, _, _ = development()
    clock = np.load(DEST / "clock_local.npy")
    valid = (h[:, -3:, 0, 13] > 0) & (clock[:, 0, None] >= np.array([1, 0.5, 0]))
    assert (clock[valid.any(1), 1:] != 0).any(1).all()
    x = h[:, -3:].copy()
    x[:, :, 5:, :3] = clock[:, None, None, 1:] + np.array(
        [[0, 0, 0], [200, 0, 0], [-200, 0, 0], [0, 200, 0], [0, -200, 0]]
    )
    x[:, :, 5:, 5] = 100 * valid[..., None]
    x[:, :, 5:, 11] = 1
    scope = np.load(DEST / "observed_local.npy", mmap_mode="r")[:, -3:, :, 2] > 0
    viewport = np.stack([frame(x[:, t], scope[:, t])[1][:, :5, 5:] for t in range(3)], 1)
    flash = np.load(OUT / "pastview-local.npz")["flash"][:, -3:, :5]
    smoke = np.zeros_like(viewport)
    for (series, demo), ix in d.groupby(["series", "demo"]).indices.items():
        with np.load(OUT / "smokecenters_local" / f"{series}_{demo}.npz") as table:
            smoke[ix] = render(d.iloc[ix], x[ix], table)[:, :, :5, 5:] > 0
    rays = np.zeros_like(viewport)
    for name, ix in d.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        r, t, i = np.where(valid[ix, :, None] & (x[ix, :, :5, 5] > 0))
        r = ix[r]
        eye = x[r, t, i, :3].copy()
        eye[:, 2] += 64 - 18 * x[r, t, i, 11]
        for j in range(5):
            torso = x[r, t, 5 + j, :3].copy()
            torso[:, 2] += 31
            rays[r, t, i, j] = clear(scene, eye, torso)
        del mesh, scene, tri
    possible = rays & viewport & ~smoke & (flash[..., None] <= 0)
    assert not possible[~valid].any()
    np.savez(OUT / "guardray-local.npz", possible=possible, rays=rays, smoke=smoke, valid=valid)
    print(valid.sum(), rays[..., 0].sum(), possible[..., 0].sum())


if __name__ == "__main__":
    main()
