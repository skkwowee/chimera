"""Static-map spectator extrapolation at +32 with frozen smoke.
Eye clearance is a proxy, not a movement or collision simulation."""

from pathlib import Path

import numpy as np
from crocoitefeedray16 import TriangleMesh, cast, clear, clouds, eye, rtcore_scene
from crocoiteopalchain16 import MASK, ROOT, development, sample

FILE = ROOT / "crocoiteopalray-peek-local.npz"


def main():
    z = sample()
    d = development()[0]
    with np.load(MASK) as b:
        s = b["s"]
    x = z["x"][s, 8]
    tick = z["t"][s] + 32
    meta = d.iloc[z["r"][s]].reset_index(drop=True)
    meta["seconds"] = (tick - z["start"][s]) / 64
    fog = clouds(meta)
    live = x[:, :, 5] > 0
    side = np.arange(10) // 5
    pair = (side[:, None] != side) & live[:, None, :] & live[:, :, None]
    delta = x[:, :, :3] - z["x"][s, 7, :, :3]
    delta[:, :, 2] = 0
    delta *= np.minimum(1, 32 / np.linalg.norm(delta, axis=2, keepdims=True).clip(1))
    out = np.zeros((*pair.shape, 4, 3), bool)
    for name, ids in meta.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="f").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        r, i, j = np.where(pair[ids])
        b = ids[r]
        src, dst = x[b, i], x[b, j]
        for mode, (l, h) in enumerate(((1, 1), (-1, -1), (1, 0), (0, 1))):
            for k, t in enumerate((1, 2, 4)):
                left, right = src.copy(), dst.copy()
                left[:, :3] += delta[b, i] * l * t
                right[:, :3] += delta[b, j] * h * t
                valid = np.ones(len(b), bool)
                if l:
                    valid &= clear(scene, eye(src), eye(left))
                if h:
                    valid &= clear(scene, eye(dst), eye(right))
                out[b, i, j, mode, k] = valid & cast(scene, fog, b, left, right)
        del mesh, scene, tri
        print(name, len(b), flush=True)
    keep = pair & ((np.arange(10) == z["p"][s, None])[:, :, None] | (np.arange(10) == z["p"][s, None])[:, None, :])
    np.testing.assert_array_equal(out[keep][:, :2], z["moves"][s, 7][keep])
    np.savez(FILE, s=s, out=out)


if __name__ == "__main__":
    main()
