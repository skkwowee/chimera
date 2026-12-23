"""Denser sampled lines. No interpolation. Restrict features by update time."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from crocoitemapscore16 import m
from crocoitewhonet16 import at, development, layout, sample
from crocoitewhorays16 import TriangleMesh, clear, clouds, eye, obscured, rtcore_scene

FILE = Path(os.environ["BRAUNITE_CACHE"]) / "crocoiteflashline-sight-local.npz"


def main():
    d = development()[0]
    z = sample()
    b, r, u, xx, w, slot, take, unique, pos, group, ids, pack, masks = layout(z)
    hs = np.array([16, 24, 32, 40, 48, 56, 64, 80])
    index = np.tile(w, len(hs))
    step = np.repeat(hs, len(w))
    sender = np.tile(slot, len(hs))
    enemy = z["i"][index]
    # Collect smoke snapshots once per clock, then reference them by index.
    meta = d.iloc[np.tile(z["r"][unique], len(hs))].reset_index(drop=True)
    meta["seconds"] = (np.tile((z["t"] - z["start"])[unique], len(hs)) + np.repeat(hs, len(unique))) / 64
    smoke = clouds(meta)
    table = np.concatenate([group + j * len(unique) for j in range(len(hs))])
    x = np.concatenate([at(z, h)[w] for h in hs])
    row = np.arange(len(index))
    valid = (
        (step <= z["remaining"][index])
        & (z["t"][index] + step < z["plant"][index])
        & (x[row, sender, 5] > 0)
        & (x[row, enemy, 5] > 0)
    )

    heading = eye(x)
    src = heading[row, sender]
    top = heading[row, enemy]
    body = x[row, enemy, :3].copy()
    body[:, 2] += 45 - 14 * x[row, enemy, 11]
    seen = np.zeros(len(row), bool)
    wall = seen.copy()
    for name, sel in d.iloc[z["r"][index]].reset_index(drop=True).groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        a = sel[valid[sel]]
        for dest in (top, body):
            ray = clear(scene, src[a], dest[a])
            wall[a] |= ray
            seen[a] |= ray & ~obscured(smoke, table[a], src[a], dest[a])
        del mesh, scene, tri
    line = seen.reshape(len(hs), -1)
    assert not line[0, masks["hidden"]].any()
    from crocoiterolealert16 import timing
    from crocoitewhowindow16 import FILE as WINDOW

    with np.load(WINDOW) as f:
        old = f["first"]
    dense = np.where(line, hs[:, None], 999).min(0)
    sparse = np.where(line[2::2], hs[2::2, None], 999).min(0)
    sparse = np.minimum(sparse, np.where(line[-1], 80, 999))
    np.testing.assert_array_equal(sparse[take], np.where(old[take] <= 80, old[take], 999))
    np.savez(FILE, w=w, slot=slot, hs=hs, line=line, wall=wall.reshape(len(hs), -1))
    hit = pack(masks["opening"])[2][pos >= 0][take]
    enemy, victim = timing(z)
    rows = []
    for mode, first in (("dense", dense), ("sparse", sparse)):
        v = first[take]
        valid = (v <= 80) & (v < enemy[w[take]])
        for name, a in dict(
            all=hit >= 0,
            early=hit <= 80,
            live=(hit <= 80) & (hit < victim[w[take]]),
            late=(hit <= 80) & (hit >= victim[w[take]]),
        ).items():
            rows.append(
                dict(
                    design=mode,
                    scope=name,
                    n=a.sum(),
                    line=(a & valid).sum(),
                    before=(a & valid & (v < victim[w[take]])).sum(),
                    prior=(a & valid & (v < hit) & (hit <= 80)).sum(),
                    tie=(a & valid & (v == hit)).sum(),
                )
            )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiteflashline.csv", index=False)


if __name__ == "__main__":
    main()
