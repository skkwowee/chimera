"""Pairwise torso exposure over independent stop, continue and turn paths."""

from pathlib import Path

import numpy as np
from firstrike16 import I, J
from history16 import OUT, development
from sight16 import TriangleMesh, clear, rtcore_scene


def main():
    d, h, _, _ = development()
    out = np.zeros((len(d), 50, 2, 3, 4, 4), bool)
    for name, ix in d.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        x = h[ix, -1]
        live = x[:, :, 5] > 0
        r, e = np.where(live[:, I] & live[:, J])
        a, b = I[e], J[e]
        eye = x[:, :, :3].copy()
        eye[:, :, 2] += 64 - 18 * x[:, :, 11]
        body = x[:, :, :3].copy()
        body[:, :, 2] += 45 - 14 * x[:, :, 11]
        step = x[:, :, :3] - h[ix, -2, :, :3]
        step[:, :, 2] = 0
        length = np.linalg.norm(step, axis=2)
        step *= np.minimum(1, 125 / length.clip(min=1))[:, :, None]
        perp = step[:, :, [1, 0, 2]].copy()
        perp[:, :, 0] *= -1
        options = np.stack([step * 0, step, (step + perp) * 0.70710678, (step - perp) * 0.70710678], 2)
        for direction, sign in enumerate((1, -1)):
            shift = np.zeros_like(options)
            moving = live[:, :, None] & (np.linalg.norm(options, axis=3) > 0)
            for t in range(3):
                next_shift = shift + sign * options
                for point in (eye, body):
                    current = point[:, :, None] + shift
                    future = point[:, :, None] + next_shift
                    moving[moving] = clear(scene, current[moving], future[moving])
                shift[moving] = next_shift[moving]
                start = eye[:, :, None] + shift
                end = body[:, :, None] + shift
                for i in range(4):
                    for j in range(4):
                        if t and not (i or j):
                            out[ix[r], e, direction, t, i, j] = out[ix[r], e, direction, 0, i, j]
                        else:
                            out[ix[r], e, direction, t, i, j] = clear(scene, start[r, a, i], end[r, b, j])
        print(name, len(ix), flush=True)
        del mesh, scene, tri
    np.testing.assert_array_equal(out[:, :, :, 0, 1, 1], np.load(OUT / "projectray-local.npy")[:, I, J][..., 1])
    np.testing.assert_array_equal(out[:, :, 0, 0, 0, 0], np.load(OUT / "sight-local.npy")[:, -1, I, J, 0])
    np.save(OUT / "pathgrid-local.npy", out)


if __name__ == "__main__":
    main()
