"""Observation labels only. Recast opening sight after a half second."""

from pathlib import Path

import numpy as np
from crocoitefeedten16 import degrees
from crocoitemarblegrid16 import FILE as GRID
from crocoitemarblegrid16 import OUT
from crocoiteopalray16 import ROOT, TriangleMesh, cast, clouds, development, rtcore_scene, sample

FILE = ROOT / "crocoiteazuriteray-local.npz"


def main():
    z = sample()
    d = development()[0]
    with np.load(GRID) as b, np.load(OUT / "exactgrid-local.npz") as e:
        s = b["s"]
        live = b["live"]
        lookup = np.zeros(len(d), int)
        lookup[e["r"]] = np.arange(len(e["r"]))
        ix = lookup[z["r"][s]]
        np.testing.assert_array_equal(z["t"][s], e["tick"][ix])
        x = e["x"][ix]
        np.testing.assert_allclose(x[:, 9], z["x"][s, 8])
    meta = d.iloc[z["r"][s]].reset_index(drop=True)
    meta["seconds"] = (z["t"][s] + 64 - z["start"][s]) / 64
    fog = clouds(meta)
    other = np.arange(10)[:, None] // 5 != np.arange(10) // 5
    active = x[:, 10, :, 5] > 0
    pair = live[:, :, None] & live[:, None, :] & other
    line = np.zeros_like(pair)
    for name, ids in meta.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="f").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        idx, u, v = np.where(pair[ids] & active[ids, :, None] & active[ids, None, :])
        r = ids[idx]
        line[r, u, v] = cast(scene, fog, r, x[r, 10, u], x[r, 10, v])
        del mesh, scene, tri
    gaze = degrees(x[:, 10])
    seen = line & (gaze <= 45) & (x[:, 10, :, 14, None] <= 0)
    print(pair.sum(), line.sum(), seen.sum())
    np.savez(FILE, s=s, pair=pair, line=line, seen=seen, active=active)


if __name__ == "__main__":
    main()
