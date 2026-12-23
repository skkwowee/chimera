"""All live rival pairs projected from kill-tick motion at frozen smoke and aim.
Blocked players revert to their initial position at each horizon."""

from pathlib import Path

import numpy as np
from crocoitebreakray16 import TriangleMesh, cast, clear, clouds, degrees, eye, rtcore_scene
from crocoiteeuclasehelixnet16 import DATA, ROOT
from crocoitefeednet16 import development, sample

FILE = ROOT / "crocoiteeuclasehelixray-local.npz"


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
            for index, sign in enumerate((1, -1)):
                for h, t in enumerate((1, 2, 4)):
                    y = a.copy()
                    y[:, :, :3] += sign * t * delta[subset]
                    valid = clear(scene, eye(a.reshape(-1, 15)), eye(y.reshape(-1, 15))).reshape(len(a), 10)
                    y[~valid] = a[~valid]
                    theta = degrees(y)
                    left, right = y[q, j], y[q, i]
                    sight = cast(scene, fog, r, left, right) & (left[:, 14] <= 0)
                    back = cast(scene, fog, r, right, left) & (right[:, 14] <= 0)
                    out[r, i, k, index, h] = np.c_[
                        sight, sight * np.exp(-theta[q, j, i] / 15), back, back * np.exp(-theta[q, i, j] / 15)
                    ]
                    if not index:
                        check = (j == z["p"][s[r]]) | (i == z["p"][s[r]])
                        np.testing.assert_array_equal(
                            (sight & valid[q, i] & valid[q, j])[check],
                            (z["moves"][s[r], 3, j, i, 0, h] & (left[:, 14] <= 0))[check],
                        )
        del mesh, scene, tri
        print(name, flush=True)
    np.savez(FILE, s=s, projection=out)


if __name__ == "__main__":
    main()
