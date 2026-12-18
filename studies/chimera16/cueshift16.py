"""Isolate listener motion from opponent motion after potential sound cues."""

from pathlib import Path

import numpy as np
from history16 import OUT, development
from sight16 import TriangleMesh, clear, rtcore_scene
from social16 import peer_index


def main():
    d, h, _, _ = development()
    fine = np.load(OUT / "finepose-local.npy", mmap_mode="r")
    x = h[:, -1]
    body = x[:, :, :3].copy()
    eye = body.copy()
    body[:, :, 2] += 45 - 14 * x[:, :, 11]
    eye[:, :, 2] += 64 - 18 * x[:, :, 11]
    side = np.arange(10) // 5
    live = x[:, :, 5] > 0
    peer = peer_index(live)
    r, i, j = np.where(live[:, :, None] & live[:, None, :] & (side[:, None] != side))
    rays = np.zeros((len(r), 7), bool)
    for name, ix in d.iloc[r].groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        u, a, b = r[ix], i[ix], j[ix]
        start = eye[u, a]
        end = body[u, b]

        def advance(p, k, t, sign, u=u, scene=scene):
            motion = (fine[u, t, k, :2] - fine[u, t - 1, k, :2]) * 2 * sign
            motion *= np.minimum(1, 62.5 / np.linalg.norm(motion, axis=1).clip(min=1))[:, None]
            dest = p.copy()
            dest[:, :2] += motion
            ok = (fine[u, t - 1, k, 5] > 0) & (fine[u, t, k, 5] > 0) & clear(scene, p, dest)
            return np.where(ok[:, None], dest, p)

        src = advance(start, a, -1, 1)
        dst = advance(end, b, -1, 1)
        for m, (s, t) in enumerate(
            [
                (start, end),
                (src, end),
                (start, dst),
                (src, dst),
                (src, advance(end, b, -1, -1)),
                (src, advance(end, b, -9, 1)),
                (src, advance(end, peer[u, b], -1, 1)),
            ]
        ):
            rays[ix, m] = clear(scene, s, t)
        del advance, mesh, scene, tri
    np.savez(OUT / "cueshift-local.npz", r=r, i=i, j=j, rays=rays)


if __name__ == "__main__":
    main()
