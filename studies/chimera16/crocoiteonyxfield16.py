"""Directed support for fixed lanes in front of opening survivors.
Half-second reads only."""

from pathlib import Path

import numpy as np
from crocoitejasperprice16 import ROUTE
from crocoiteonyxray16 import FILE as RAY
from crocoiteonyxray16 import (
    GRID,
    ROOT,
    TriangleMesh,
    anchors,
    clear,
    clouds,
    cosine,
    development,
    eye,
    graph,
    obscured,
    rtcore_scene,
    sample,
)

FILE = ROOT / "crocoiteonyxfield-local.npz"


def main():
    z = sample()
    d = development()[0]
    with np.load(ROUTE) as b:
        s = b["s"]
        live = b["live"]
    x = z["x"][s, 8]
    meta = d.iloc[z["r"][s]].reset_index(drop=True)
    meta["seconds"] = (z["t"][s] + 32 - z["start"][s]) / 64
    fog = clouds(meta)
    lane = np.zeros((len(s), 10, 3))
    valid = np.zeros_like(live)
    line = np.zeros((len(s), 10, 10), bool)
    wall = np.zeros_like(line)
    angle = np.zeros_like(line, float)
    for name, ids in meta.groupby("map").indices.items():
        root = Path.home() / ".awpy"
        tree, _ = graph(root / "navs" / f"de_{name}.json")
        tri = np.fromfile(root / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        for sub in np.array_split(ids, 1 + len(ids) // 300):
            q, w = np.where(live[sub])
            r = sub[q]
            lane[r, w], valid[r, w] = anchors(scene, tree, x[r, w], fog, r)
            q, w, u = np.where(valid[sub, :, None] & live[sub, None, :])
            r = sub[q]
            dst = lane[r, w]
            src = x[r, u]
            first = eye(src)
            vis = clear(scene, first, dst)
            line[r, w, u] = vis & ~obscured(fog, r, first, dst)
            wall[r, w, u] = vis
            angle[r, w, u] = cosine(src, dst)
        del mesh, scene, tri
        print(name, valid[ids].sum(), flush=True)
    out = dict(s=s, live=live, lane=lane, valid=valid, line=line, wall=wall, angle=angle)
    with np.load(GRID) as b, np.load(RAY) as a:
        for k, v in out.items():
            np.testing.assert_allclose(v[b["ix"]], a[k][:, 0] if k in ("line", "wall", "angle") else a[k])
    print(valid.sum(), live.sum())
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
