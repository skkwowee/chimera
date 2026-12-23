"""All live rival pairs projected from kill-tick motion at frozen smoke and aim.
Blocked players revert to their initial position at each horizon."""

from pathlib import Path

import numpy as np
from crocoitebreakray16 import TriangleMesh, cast, clear, clouds, degrees, eye, rtcore_scene
from crocoiteeuclaseindigonet16 import DATA, OUT
from crocoitefeednet16 import development, sample

FILE = OUT / "crocoiteeuclaseindigoray-local.npz"


def main():
    z = sample()
    d = development()[0]
    with np.load(DATA) as b:
        s = b["s"]
        ok = b["mask"]
    x = z["x"][s, 4]
    delta = x[:, :, :3] - z["x"][s, 2, :, :3]
    delta[:, :, 2] = 0
    delta *= np.minimum(1, 32 / np.linalg.norm(delta, axis=2, keepdims=True).clip(1))
    meta = d.iloc[z["r"][s]].reset_index(drop=True)
    meta["seconds"] = (z["t"][s] - z["start"][s]) / 64
    fog = clouds(meta)
    out = np.zeros((*ok.shape, 2, 3, 4), "f")
    for name, ids in meta.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        for subset in np.array_split(ids, 1 + len(ids) // 400):
            q, i, k = np.where(ok[subset])
            j = 5 * (1 - i // 5) + k
            r = subset[q]
            a = x[subset]
            for side in range(2):
                index = (i // 5 == side).astype(int)
                for h, t in enumerate((1, 2, 4)):
                    y = a.copy()
                    moving = slice(5 * side, 5 * side + 5)
                    y[:, moving, :3] += t * delta[subset, moving]
                    valid = clear(scene, eye(a.reshape(-1, 15)), eye(y.reshape(-1, 15))).reshape(len(a), 10)
                    y[~valid] = a[~valid]
                    theta = degrees(y)
                    left, right = y[q, j], y[q, i]
                    sight = cast(scene, fog, r, left, right) & (left[:, 14] <= 0)
                    back = cast(scene, fog, r, right, left) & (right[:, 14] <= 0)
                    out[r, i, k, index, h] = np.c_[
                        sight, sight * np.exp(-theta[q, j, i] / 15), back, back * np.exp(-theta[q, i, j] / 15)
                    ]
        del mesh, scene, tri
        print(name, flush=True)
    r, i, k = np.where(ok)
    j = 5 * (1 - i // 5) + k
    # Slot zero advances shooter alone. Slot one advances possible victim alone.
    np.testing.assert_array_equal(out[r, i, k, 0, :, :2], out[r, j, i % 5, 1, :, 2:])
    np.savez(FILE, s=s, projection=out)


if __name__ == "__main__":
    main()
