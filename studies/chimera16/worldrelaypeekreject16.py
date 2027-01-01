"""Separate floor support failures from blocked horizontal movement."""

from pathlib import Path

import numpy as np
import pandas as pd
from sight16 import TriangleMesh, clear, rtcore_scene
from worldrelaypeekwall16 import OUT, feasible, inputs, snapshots


def run():
    d = inputs(resources=True)[0]
    poses, left = snapshots(d)
    old, x, actual = poses[:, 0], poses[:, 1], poses[:, 3]
    v = x[:, :, :3] - old[:, :, :3]
    v[:, :, 2] = 0
    v *= np.minimum(1, 65 / np.linalg.norm(v, axis=2, keepdims=True).clip(min=1))
    flags = np.zeros(x.shape[:2], np.int8)
    for name, ix in d.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        a, i = np.where((x[ix, :, 5] > 0) & (np.linalg.norm(v[ix], axis=2) > 0))
        r = ix[a]
        start = x[r, i, :3]
        end = start + v[r, i]
        flags[r, i] = clear(scene, end + [0, 0, 18], end - [0, 0, 24])
        for h in [18, 46]:
            flags[r, i] |= 2 * (~clear(scene, start + [0, 0, h], end + [0, 0, h])).astype(np.int8)
        del mesh, scene, tri
    np.testing.assert_array_equal(flags > 0, (feasible(d, x, v) != v).any(2))
    keep = (left[:, None] > 16) & (actual[:, :, 5] > 0) & (x[:, :, 5] > 0) & (flags > 0)
    delta = actual[:, :, :3] - x[:, :, :3]
    errors = {}
    for label, move in [("raw", v), ("stop", 0 * v), ("half", v / 2)]:
        errors[label] = np.linalg.norm((delta - move)[:, :, :2], axis=2)[keep]
    frame = pd.DataFrame(
        dict(
            reason=np.array(["pass", "floor", "segment", "both"])[flags[keep]],
            n=1,
            vertical=np.abs(delta[:, :, 2])[keep],
            **errors,
        )
    )
    out = frame.groupby("reason").agg(dict(n="sum", vertical="mean", raw="mean", stop="mean", half="mean"))
    print(out)
    out.to_csv(OUT / "worldrelaypeekreject16_motion.csv", float_format="%.6f")


if __name__ == "__main__":
    run()
