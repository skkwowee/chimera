"""Static segment obstruction for all live players in archived development replays."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from embreex import rtcore_scene
from embreex.mesh_construction import TriangleMesh
from history16 import OUT, development


def clear(scene, start, end):
    direction = np.ascontiguousarray(end - start, dtype=np.float32)
    t = scene.run(np.ascontiguousarray(start, dtype=np.float32), direction, query="DISTANCE")
    return t > 1


def main(frames=2, profile="sight"):
    d, h, _, _ = development()
    result = np.zeros((len(d), frames, 10, 10, 4), bool)
    hashes = []
    for name, ix in d.groupby("map").indices.items():
        path = Path.home() / ".awpy/tris" / f"de_{name}.tri"
        tri = np.fromfile(path, dtype="<f4").reshape(-1, 3, 3)
        assert np.isfinite(tri).all()
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        x = h[ix, -frames:]
        live = x[..., 5] > 0
        r, t, i, j = np.where(live[:, :, :, None] & live[:, :, None, :] & ~np.eye(10, dtype=bool))
        start = x[r, t, i, :3].copy()
        start[:, 2] += 64 - 18 * x[r, t, i, 11]
        end = x[r, t, j, :3].copy()
        end[:, 2] += 45 - 14 * x[r, t, j, 11]
        head = x[r, t, j, :3].copy()
        head[:, 2] += 64 - 18 * x[r, t, j, 11]
        delta = end - start
        offset = np.column_stack([-delta[:, 1], delta[:, 0], np.zeros(len(r), dtype=np.float32)])
        offset *= 12 / np.linalg.norm(offset, axis=1, keepdims=True).clip(min=1)
        rays = np.column_stack([clear(scene, start, p) for p in (end, head, end + offset, end - offset)])
        result[ix[r], t, i, j] = rays
        hashes.append(
            dict(
                map=name,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                triangles=len(tri),
                pairs=len(r),
                torso=rays[:, 0].sum(),
                any_clear=rays.any(1).sum(),
            )
        )
        print(name, len(r), rays.mean(), flush=True)
        del mesh, scene, tri
    np.save(OUT / f"{profile}-local.npy", result)
    pd.DataFrame(hashes).to_csv(OUT / f"{profile}mesh.csv", index=False)


if __name__ == "__main__":
    main()
