"""Frozen vs constant-velocity hypotheses for how a line could open.
Clip speed at 250 units/s. Head and torso tests approximate travel only."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from crocoitemapscore16 import m
from crocoitepulserays16 import refresh
from crocoitewhonet16 import at, development, layout, sample
from crocoitewhorays16 import TriangleMesh, clear, clouds, eye, obscured, rtcore_scene

FILE = Path(os.environ["BRAUNITE_CACHE"]) / "crocoitewhomutual-motion-local.npz"


def main():
    d = development()[0]
    z = sample()
    b, r, u, xx, w, slot, take, unique, pos, group, ids, pack, masks = layout(z)
    x = at(z, 16)
    meta = d.iloc[z["r"]].reset_index(drop=True)
    meta["seconds"] = (z["t"] + 16 - z["start"]) / 64
    smoke = clouds(meta)
    face = eye(x)
    body = x[:, :, :3].copy()
    body[:, :, 2] += 45 - 14 * x[:, :, 11]
    speed = (x[:, :, :3] - at(z, 0)[:, :, :3]) * 4
    speed[:, :, 2] = 0
    speed *= 250 / np.linalg.norm(speed, axis=2, keepdims=True).clip(250)
    old = (at(z, 0)[:, :, :3] - at(z, -16)[:, :, :3]) * 4
    old[:, :, 2] = 0
    old *= 250 / np.linalg.norm(old, axis=2, keepdims=True).clip(250)
    modes = np.array([[0, 0], [1, 0], [0, 1], [1, 1], [-1, 0], [0, -1], [-1, -1], [0, 0]], "f")
    times = np.array([0.125, 0.25, 0.5, 0.75], "f")
    out = np.zeros((len(w), len(modes), len(times), 3), bool)
    for name, ix in meta.iloc[w].reset_index(drop=True).groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        for h in range(0, len(ix), 800):
            idx = ix[h : h + 800]
            q = w[idx]

            def project(who, j, q=q, scene=scene):
                delta = speed[q, who, None, :] * modes[None, :, j, None]
                delta[:, -1] = old[q, who]
                off = (delta[:, :, None, :] * times[None, None, :, None]).reshape(-1, 3)
                head = np.repeat(face[q, who], len(modes) * len(times), 0)
                torso = np.repeat(body[q, who], len(modes) * len(times), 0)
                return head + off, torso + off, clear(scene, head, head + off) & clear(scene, torso, torso + off)

            start, _, a = project(slot[idx], 0)
            head, torso, c = project(z["i"][q], 1)
            rows = np.repeat(q, len(times) * len(modes))
            view = (clear(scene, start, head) & ~obscured(smoke, rows, start, head)) | (
                clear(scene, start, torso) & ~obscured(smoke, rows, start, torso)
            )
            out[idx] = np.stack([view & a & c, a, c], 1).reshape(len(idx), len(modes), len(times), 3)
        del mesh, scene, tri
    np.testing.assert_array_equal(out[:, 0, 0, 0], refresh(z)[w, 1, slot, z["i"][w], 0])
    np.savez(FILE, w=w, slot=slot, out=out)
    _, _, t = pack(masks["opening"])
    y = np.isfinite(t[pos >= 0])[take]
    rows = []
    for j, k in enumerate(("none", "ally", "enemy", "both", "back", "backenemy", "reverse", "old")):
        on = out[take, j, :, 0].any(1)
        rows.append(dict(design=k, n=on.sum(), hits=y[on].sum(), eligible=len(y)))
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitewhomutual.csv", index=False)


if __name__ == "__main__":
    main()
