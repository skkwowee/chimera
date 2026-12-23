"""World and approximate smoke rays on absolute shot clocks.
Only clocks at or before a forecast may enter its inputs."""

from pathlib import Path

import numpy as np
import pandas as pd
from crocoiteonairraw16 import OUT, ROOT, development, read
from crocoiteonsetrays16 import TriangleMesh, clear, clouds, eye, obscured, rtcore_scene

FILE = ROOT.parent / "crocoiteonairray-sight-local.npz"
OFF = np.array([-16, -8, -1, 0, 8, 16, 24, 32])


def main():
    z = read()
    d = development()[0]
    n = len(z["r"])
    meta = d.iloc[np.repeat(z["r"], len(OFF))].reset_index(drop=True)
    meta["seconds"] = ((z["t"] - z["start"])[:, None] + OFF).ravel() / 64
    fog = clouds(meta)
    view = np.zeros((len(meta), 10, 10), bool)
    veil = np.zeros_like(view)
    cross = np.arange(10)[:, None] // 5 != np.arange(10) // 5
    ix = np.searchsorted(z["off"], OFF)
    np.testing.assert_array_equal(z["off"][ix], OFF)
    for name, ids in meta.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        for l in range(0, len(ids), 1500):
            a = ids[l : l + 1500]
            x = z["x"][a // len(OFF), ix[a % len(OFF)]]
            live = x[:, :, 5] > 0
            r, i, j = np.where(live[:, :, None] & live[:, None, :] & cross)
            e = eye(x)
            src = e[r, i]
            head = e[r, j]
            body = x[r, j, :3].copy()
            body[:, 2] += 45 - 14 * x[r, j, 11]
            one = clear(scene, src, head)
            two = clear(scene, src, body)
            seen = (one & ~obscured(fog, a[r], src, head)) | (two & ~obscured(fog, a[r], src, body))
            view[a[r], i, j] = seen
            veil[a[r], i, j] = (one | two) & ~seen
        del mesh, scene, tri
        print(name, len(ids), flush=True)
    shape = (n, len(OFF), 10, 10)
    np.savez(FILE, r=z["r"], t=z["t"], i=z["i"], off=OFF, view=view.reshape(shape), veil=veil.reshape(shape))
    rows = []
    for name, idx in d.iloc[z["r"]].reset_index(drop=True).groupby("map").indices.items():
        a = z["x"][idx, np.searchsorted(z["off"], 0)]
        rows.append(
            dict(
                map=name,
                onsets=len(idx),
                live=(a[:, :, 5] > 0).sum(),
                intact=(a[:, :, 5] > 0).all(1).sum(),
                clear=view.reshape(shape)[idx, 3].sum(),
                smoke=veil.reshape(shape)[idx, 3].sum(),
            )
        )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteonairray.csv", index=False)


if __name__ == "__main__":
    main()
