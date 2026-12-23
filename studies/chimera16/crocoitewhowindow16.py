"""Sample post-update line creation as an outcome only. Keep all candidates.
Timing at +32,48,64,80,112,128,192,256. No future geometry enters features."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from crocoitemapscore16 import m
from crocoitewhonet16 import at, development, layout, sample
from crocoitewhorays16 import FILE as RAYS
from crocoitewhorays16 import TriangleMesh, clear, clouds, eye, obscured, rtcore_scene

FILE = Path(os.environ["BRAUNITE_CACHE"]) / "crocoitewhowindow-line-local.npz"


def main():
    d = development()[0]
    z = sample()
    b, r, u, xx, w, slot, take, unique, pos, group, ids, pack, masks = layout(z)
    hs = np.array([32, 48, 64, 80, 112, 128, 192, 256])
    index = np.tile(w, len(hs))
    step = np.repeat(hs, len(w))
    sender = np.tile(slot, len(hs))
    victim = z["j"][index]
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
    safe = x[row, victim, 5] > 0
    heading = eye(x)
    src = heading[row, sender]
    top = heading[row, enemy]
    body = x[row, enemy, :3].copy()
    body[:, 2] += 45 - 14 * x[row, enemy, 11]
    seen = np.zeros(len(row), bool)
    for name, sel in d.iloc[z["r"][index]].reset_index(drop=True).groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        a = sel[valid[sel]]
        for dest in (top, body):
            seen[a] |= clear(scene, src[a], dest[a]) & ~obscured(smoke, table[a], src[a], dest[a])
        del mesh, scene, tri
    first = np.where(seen, step, 999).reshape(len(hs), -1).min(0)
    before = np.where(seen & safe, step, 999).reshape(len(hs), -1).min(0)
    np.savez(FILE, w=w, slot=slot, first=first, before=before)
    with np.load(RAYS) as f:
        opened = f["opened"][take]
    rows = []
    for j, dist in enumerate((36, 76, 150)):
        for flag in (True, False):
            sel = opened[:, j].any(1) == flag
            for h in hs:
                rows.append(
                    dict(
                        distance=dist,
                        available=flag,
                        tick=h,
                        n=sel.sum(),
                        seen=(first[take][sel] <= h).sum(),
                        before=(before[take][sel] <= h).sum(),
                    )
                )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitewhowindow.csv", index=False)


if __name__ == "__main__":
    main()
