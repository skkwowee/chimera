"""All live opponent sight lines at independent pickup-relative clocks."""

import numpy as np
from crocoiteeuclasekiteraw16 import FILE as RAW
from crocoiteeuclasekiteraw16 import OFF, OUT, development
from crocoiteeuclasekiteray16 import cast, clouds, scene_for

FILE = OUT / "crocoiteeuclasekitecast-local.npz"


def main():
    d = development()[0]
    with np.load(RAW) as f:
        z = dict(f)
    n = len(z["r"])
    rows = np.repeat(np.arange(n), len(OFF))
    x = z["x"].reshape(len(rows), 10, -1)
    alive = x[:, :, 5] > 0
    meta = d.iloc[z["r"][rows]].reset_index(drop=True)
    meta["seconds"] = (z["t"][rows] + np.tile(OFF, n) - z["start"][rows]) / 64
    fog = clouds(meta)
    ids = np.arange(10) // 5
    valid = alive[:, :, None] & alive[:, None, :] & (ids[:, None] != ids)
    out = np.zeros((*valid.shape, 2), bool)
    for name, ix in meta.groupby("map").indices.items():
        scene, tri, mesh = scene_for(name)
        r, i, j = np.where(valid[ix])
        a = ix[r]
        out[a, i, j] = np.stack(cast(scene, fog, a, x[a, i], x[a, j]), 1)
        del mesh, scene, tri
    print(valid.sum(), out.sum((0, 1, 2)))
    np.savez(FILE, sight=out.reshape(n, len(OFF), 10, 10, 2))


if __name__ == "__main__":
    main()
