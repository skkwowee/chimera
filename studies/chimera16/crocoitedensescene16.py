"""At the first clear ray, reconstruct the whole board and probe
whether this view will last at constant velocity. No future poses."""

from pathlib import Path

import numpy as np
import pandas as pd
from crocoitedenseray16 import (
    GRID,
    OUT,
    ROOT,
    TriangleMesh,
    cast,
    clear,
    clouds,
    development,
    eye,
    read,
    rtcore_scene,
    sample,
)
from crocoitedenseupdate16 import FILE as UPDATE
from crocoitedenseupdate16 import scale

FILE = ROOT.parent / "crocoitedensescene-board-local.npz"


def main():
    z = sample()
    d = development()[0]
    with np.load(UPDATE) as f:
        s, w, p, v, h = [f[k] for k in ("s", "w", "p", "v", "h")]
    data, _, ids, _ = read()
    q = np.searchsorted(ids, s)
    t = np.searchsorted(GRID, h)
    x = data[q, t]
    prev = data[q, t - 1]
    meta = d.iloc[z["r"][s]].reset_index(drop=True)
    meta["seconds"] = (z["t"][s] + h - z["start"][s]) / 64
    smoke = clouds(meta)
    live = x[:, :, 5] > 0
    slot = np.arange(10)
    pairs = live[:, :, None] & live[:, None, :] & (slot[:, None] // 5 != slot // 5)
    view = np.zeros_like(pairs)
    probe = np.zeros((len(x), 2, 4, 3), bool)
    rows = []
    for name, ix in meta.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        r, i, j = np.where(pairs[ix])
        b = ix[r]
        view[b, i, j] = cast(scene, smoke, b, x[b, i], x[b, j])
        src, dst = x[ix, w[ix]], x[ix, p[ix]]
        first = scale(src[:, :3] - prev[ix, w[ix], :3])
        second = scale(dst[:, :3] - prev[ix, p[ix], :3])
        for m, sign in enumerate((1, -1)):
            for k, step in enumerate((1, 2, 4, 8)):
                a, c = src.copy(), dst.copy()
                a[:, :3] += sign * step * first
                c[:, :3] += sign * step * second
                own = clear(scene, eye(src), eye(a))
                enemy = clear(scene, eye(dst), eye(c))
                probe[ix, m, k] = np.c_[
                    own & cast(scene, smoke, ix, a, dst),
                    enemy & cast(scene, smoke, ix, src, c),
                    own & enemy & cast(scene, smoke, ix, a, c),
                ]
        del mesh, scene, tri
        rows.append(dict(map=name, n=len(ix), lines=view[ix].sum(), sustain=probe[ix, 0, 2, 2].sum()))
    assert view[np.arange(len(s)), w, p].all()
    np.savez(FILE, s=s, w=w, p=p, v=v, h=h, view=view, probe=probe, x=x, prev=prev)
    pd.DataFrame(rows).to_csv(OUT / "crocoitedensescene.csv", index=False)


if __name__ == "__main__":
    main()
