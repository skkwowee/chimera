"""Joint local position probes for the teammate and the shooter at +16.
Axes 0 stationary and 1..8 offsets. Approximate straight travel only."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from crocoitewhonet16 import at, development, layout, sample
from crocoitewhorays16 import AXIS, TriangleMesh, clear, clouds, eye, m, obscured, rtcore_scene
from crocoitewhorays16 import FILE as RAYS

FILE = Path(os.environ["BRAUNITE_CACHE"]) / "crocoiterescuegrid-pair-local.npz"


def main():
    d = development()[0]
    z = sample()
    b, r, u, xx, w, slot, take, unique, pos, group, ids, pack, masks = layout(z)
    keep = masks["hidden"]
    w, slot = w[keep], slot[keep]
    meta = d.iloc[z["r"]].reset_index(drop=True)
    meta["seconds"] = (z["t"] + 16 - z["start"]) / 64
    fog = clouds(meta)
    a = at(z, 16)
    eyes = eye(a)
    body = a[:, :, :3].copy()
    body[:, :, 2] += 45 - 14 * a[:, :, 11]
    steps = np.vstack([np.zeros((1, 3), "f"), AXIS])
    grid = np.zeros((len(w), 3, 9, 9), bool)
    distance = np.array([36, 76, 150], "f")
    delta = steps[None] * distance[:, None, None]
    for name, j in meta.iloc[w].reset_index(drop=True).groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        for start in range(0, len(j), 128):
            ix = j[start : start + 128]
            q = w[ix]

            def endpoints(who, q=q, scene=scene):
                flags = []
                points = []
                for pose in (eyes, body):
                    src = pose[q, who, None, None, :]
                    dst = src + delta
                    points.append(dst)
                    flags.append(
                        clear(scene, np.broadcast_to(src, dst.shape).reshape(-1, 3).copy(), dst.reshape(-1, 3)).reshape(
                            -1, 3, 9
                        )
                    )
                ok = flags[0] & flags[1]
                ok[:, :, 0] = True
                return points, ok

            ally, v = endpoints(slot[ix])
            enemy, c = endpoints(z["i"][q])
            h, l, s, t = np.where(v[:, :, :, None] & c[:, :, None, :])
            src = ally[0][h, l, s]
            for pose in enemy:
                dst = pose[h, l, t]
                grid[ix[h], l, s, t] |= clear(scene, src, dst) & ~obscured(fog, q[h], src, dst)
        del mesh, scene, tri
    assert not grid[:, :, 0, 0].any()
    with np.load(RAYS) as f:
        np.testing.assert_array_equal(grid[:, :, 1:, 0], f["opened"][keep])
    np.savez(FILE, w=w, slot=slot, grid=grid)
    rows = []
    for k, dist in enumerate(distance):
        ally = grid[:, k, :, 0].any(1)
        shooter = grid[:, k, 0, :].any(1)
        both = grid[:, k].any((1, 2))
        rows.append(
            dict(
                radius=dist,
                n=len(w),
                ally=ally.sum(),
                shooter=shooter.sum(),
                both=both.sum(),
                combined=(both & ~ally & ~shooter).sum(),
            )
        )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiterescuegrid.csv", index=False)


if __name__ == "__main__":
    main()
