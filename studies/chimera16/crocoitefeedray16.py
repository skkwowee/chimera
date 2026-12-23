"""Death relative geometry with frozen smoke projections. All later
landmarks require independent phase and survival checks before use."""

from pathlib import Path

import numpy as np
import pandas as pd
from crocoitebreakray16 import TriangleMesh, cast, clear, clouds, development, eye, rtcore_scene
from crocoitefeedraw16 import OFF, OUT, ROOT, read
from crocoiteonsetrays16 import obscured

FILE = ROOT.parent / "crocoitefeedray-sight-local.npz"
HS = np.array([-16, -8, -1, 0, 8, 16, 24, 32])


def main():
    z = read()
    d = development()[0]
    s = np.repeat(np.arange(len(z["r"])), len(HS))
    h = np.tile(HS, len(z["r"]))
    meta = d.iloc[z["r"][s]].reset_index(drop=True)
    meta["seconds"] = (z["t"][s] + h - z["start"][s]) / 64
    fog = clouds(meta)
    x = z["x"][s, np.searchsorted(OFF, h)]
    live = x[:, :, 5] > 0
    a = np.arange(10)
    opp = a[:, None] // 5 != a // 5
    allowed = live[:, :, None] & live[:, None, :] & opp
    view = np.zeros_like(allowed)
    veil = np.zeros_like(allowed)
    moves = np.zeros((*view.shape, 2, 3), bool)
    prev = z["x"][s, np.searchsorted(OFF, h - 8)]
    delta = x[:, :, :3] - prev[:, :, :3]
    delta[:, :, 2] = 0
    delta *= np.minimum(1, 32 / np.linalg.norm(delta, axis=2, keepdims=True).clip(1))
    rows = []
    for name, ids in meta.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        r, i, j = np.where(allowed[ids])
        b = ids[r]
        src, dst = x[b, i], x[b, j]
        start, head = eye(src), eye(dst)
        body = dst[:, :3].copy()
        body[:, 2] += 45 - 14 * dst[:, 11]
        one = clear(scene, start, head)
        two = clear(scene, start, body)
        seen = (one & ~obscured(fog, b, start, head)) | (two & ~obscured(fog, b, start, body))
        view[b, i, j] = seen
        veil[b, i, j] = (one | two) & ~seen
        keep = np.isin(h[b], [0, 16, 32]) & ((i == z["p"][s[b]]) | (j == z["p"][s[b]]))
        b, i, j = b[keep], i[keep], j[keep]
        src, dst = x[b, i], x[b, j]
        for m, sign in enumerate((1, -1)):
            for k, t in enumerate((1, 2, 4)):
                left, right = src.copy(), dst.copy()
                left[:, :3] += delta[b, i] * sign * t
                right[:, :3] += delta[b, j] * sign * t
                valid = clear(scene, eye(src), eye(left)) & clear(scene, eye(dst), eye(right))
                moves[b, i, j, m, k] = valid & cast(scene, fog, b, left, right)
        del mesh, scene, tri
        print(name, len(ids), flush=True)
        rows.append(
            dict(map=name, kills=len(ids) // len(HS), rays=len(r), clear=seen.sum(), veiled=((one | two) & ~seen).sum())
        )

    def pack(v):
        return v.reshape(len(z["r"]), len(HS), *v.shape[1:])

    np.savez(FILE, r=z["r"], t=z["t"], p=z["p"], w=z["w"], view=pack(view), veil=pack(veil), moves=pack(moves), hs=HS)
    pd.DataFrame(rows).to_csv(OUT / "crocoitefeedray.csv", index=False)


if __name__ == "__main__":
    main()
