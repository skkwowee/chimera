"""Estimate static cover for a stationary, continuing or reversing enemy."""

from pathlib import Path

import numpy as np
from burnrace16 import I, J
from history16 import OUT, development
from sight16 import TriangleMesh, clear, rtcore_scene


def main():
    d, h, _, _ = development()
    flight = np.load(OUT / "flight-local.npy")
    path = np.load(OUT / "flightpath-local.npz")["position"]
    fine = np.load(OUT / "finepose-local.npy", mmap_mode="r")
    r, e = np.where((flight[:, I, 0] > 0) & (h[:, -1, J, 5] > 0))
    i, j = I[e], J[e]
    left = (105 - flight[r, i, 0]) / 64
    body = h[r, -1, j, :3].copy()
    duck = h[r, -1, j, 11].clip(0, 1)
    velocity = (fine[r, -1, j, :2] - fine[r, -2, j, :2]) * 8
    velocity[(fine[r, -2:, j, 5] <= 0).any(1)] = 0
    velocity *= np.minimum(1, 250 / np.linalg.norm(velocity, axis=1).clip(min=1))[:, None]
    motion = velocity * left.clip(max=0.5)[:, None]
    data = dict(r=r, i=i, j=j, base=np.c_[left, h[r, -1, j, 5:7]])
    for name, ix in d.iloc[r].groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        for label, k, sign in [("still", 2, 0), ("move", 2, 1), ("reverse", 2, -1), ("soft", 3, 1)]:
            src = path[r[ix], i[ix], k]
            center = body[ix].copy()
            center[:, 2] += 36 - 10 * duck[ix]
            if sign:
                dest = center.copy()
                dest[:, :2] += sign * motion[ix]
                ok = clear(scene, center, dest)
                center[ok] = dest[ok]
            diff = center - src
            side = diff[:, [1, 0]] * [1, -1]
            side *= 13 / np.linalg.norm(side, axis=1).clip(min=1)[:, None]
            rays = []
            for height, width in [(0, 0), (-26, 0), (26, 0), (7, 1), (7, -1)]:
                point = center.copy()
                point[:, 2] += height * (1 - 0.3 * duck[ix])
                point[:, :2] += width * side
                rays.append(clear(scene, src, point))
            data.setdefault(label, np.zeros((len(r), 3)))[ix] = np.c_[
                np.linalg.norm(diff, axis=1), rays[0], np.mean(rays, axis=0)
            ]
        del mesh, scene, tri
    assert all(np.isfinite(x).all() for x in data.values())
    np.savez(OUT / "blastbody-local.npz", **data)


if __name__ == "__main__":
    main()
