"""At original landmarks cast lateral visibility for every live opponent pair.
No contact selection or updated frame enters these fields."""

from pathlib import Path

import numpy as np
from crocoiteeuclaseopalscore16 import OUT, load
from crocoitefeedray16 import TriangleMesh, cast, clear, clouds, eye, rtcore_scene

FILE = OUT / "crocoiteeuclaseberylgatemap-local.npz"


def main():
    b, z, d, _ = load()
    s = b["s"]
    x = z["x"][s, 4]
    meta = d.iloc[z["r"][s]].reset_index(drop=True)
    meta["seconds"] = (z["t"][s] - z["start"][s]) / 64
    fog = clouds(meta)
    live = b["mask"]
    out = np.zeros((*live.shape, 4), bool)
    for name, ids in meta.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        r, i, k = np.where(live[ids])
        for part in np.array_split(np.arange(len(r)), 1 + len(r) // 7000):
            n = ids[r[part]]
            a = i[part]
            v = 5 * (1 - a // 5) + k[part]
            left = x[n, a]
            right = x[n, v]
            np.testing.assert_array_equal(cast(scene, fog, n, left, right), z["view"][s[n], 3, a, v])
            diff = left[:, :3] - right[:, :3]
            perp = np.stack([-diff[:, 1], diff[:, 0], np.zeros(len(n))], 1)
            perp /= np.linalg.norm(perp, axis=1, keepdims=True).clip(1)
            for col, mult in enumerate((-48, -24, 24, 48)):
                l = left.copy()
                l[:, :3] += perp * mult
                valid = clear(scene, eye(left), eye(l))
                out[n, a, k[part], col] = valid & cast(scene, fog, n, l, right)
        del mesh, scene, tri
        print(name, len(r), flush=True)
    np.savez(FILE, side=out)


if __name__ == "__main__":
    main()
