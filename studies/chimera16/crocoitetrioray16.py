"""Hypothetical line openings from small eye displacements. Not a
navigation or sound engine. No later player poses or outcomes."""

from pathlib import Path

import numpy as np
import pandas as pd
from crocoitecontestscore16 import development, read, sample
from crocoiteonairray16 import OUT, ROOT, TriangleMesh, clear, clouds, eye, obscured, rtcore_scene

FILE = ROOT.parent / "crocoitetrioray-peek-local.npz"


def main():
    z = sample()
    a = read()
    s, h = a["s"], a["h"]
    d = development()[0]
    meta = d.iloc[z["r"][s]].reset_index(drop=True)
    meta["seconds"] = (z["t"][s] + h - z["start"][s]) / 64
    fog = clouds(meta)
    x = z["x"][s, np.searchsorted(z["off"], h)]
    old = z["x"][s, np.searchsorted(z["off"], h - 8)]
    out = np.zeros((len(s), 10, 10, 7), bool)
    rows = []
    for name, ids in meta.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        for lo in range(0, len(ids), 500):
            m = ids[lo : lo + 500]
            live = x[m, :, 5] > 0
            r, p, q = np.where(live[:, :, None] & live[:, None, :] & ~np.eye(10, dtype=bool))
            r = m[r]
            src = eye(x[r, p])
            dst = eye(x[r, q])
            out[r, p, q, 0] = clear(scene, src, dst) & ~obscured(fog, r, src, dst)
            use = p // 5 != q // 5
            r, p, q, src, dst = [v[use] for v in (r, p, q, src, dst)]
            delta = dst - src
            side = np.c_[-delta[:, 1], delta[:, 0], np.zeros(len(r), "f")]
            side /= np.linalg.norm(side, axis=1, keepdims=True).clip(1)
            step = x[r, p, :3] - old[r, p, :3]
            step[:, 2] = 0
            step *= np.minimum(2.0, 64 / np.linalg.norm(step, axis=1, keepdims=True).clip(1))
            for j, offset in enumerate((side * 48, -side * 48, side * 96, -side * 96, step, -step), 1):
                probe = src + offset
                out[r, p, q, j] = clear(scene, src, probe) & clear(scene, probe, dst) & ~obscured(fog, r, probe, dst)
        rows.append(
            dict(
                map=name,
                n=len(ids),
                lines=out[ids, :, :, 0].sum(),
                opened=(~out[ids, :, :, 0] & out[ids, :, :, 1:5].any(3)).sum(),
            )
        )
        del mesh, scene, tri
        print(name, len(ids), flush=True)
    np.savez(FILE, s=s, h=h, out=out)
    pd.DataFrame(rows).to_csv(OUT / "crocoitetrioray.csv", index=False)


if __name__ == "__main__":
    main()
