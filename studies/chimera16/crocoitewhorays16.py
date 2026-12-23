"""Static peek opportunities at the update. No pathfinding, acceleration,
collision hull, moving enemy or player knowledge is assumed."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from crocoitemapscore16 import m
from crocoiteonsetrays16 import TriangleMesh, clear, clouds, eye, obscured, rtcore_scene
from crocoitepulserays16 import refresh
from crocoitewhonet16 import at, development, layout, sample

FILE = Path(os.environ["BRAUNITE_CACHE"]) / "crocoitewhorays-offset-local.npz"
AXIS = np.c_[np.cos(np.arange(8) * np.pi / 4), np.sin(np.arange(8) * np.pi / 4), np.zeros(8)].astype("f")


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
    offsets = np.concatenate([np.zeros((1, 3), "f"), AXIS * 36, AXIS * 76, AXIS * 150])
    free = np.zeros((len(w), len(offsets)), bool)
    wall = np.zeros_like(free)
    opened = np.zeros_like(free)
    for name, ix in meta.iloc[w].reset_index(drop=True).groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        for h in range(0, len(ix), 800):
            idx = ix[h : h + 800]
            j = np.repeat(idx, len(offsets))
            motion = np.tile(offsets, (len(idx), 1))
            q = w[j]
            ally = slot[j]
            enemy = z["i"][q]
            start = face[q, ally]
            low = body[q, ally]
            travel = clear(scene, start, start + motion) & clear(scene, low, low + motion)
            travel[:: len(offsets)] = True
            src = start + motion
            head = face[q, enemy]
            torso = body[q, enemy]
            one = clear(scene, src, head)
            two = clear(scene, src, torso)
            vis = (one & ~obscured(smoke, q, src, head)) | (two & ~obscured(smoke, q, src, torso))
            for table, v in ((free, travel), (wall, travel & (one | two)), (opened, travel & vis)):
                table[idx] = v.reshape(len(idx), -1)
        del mesh, scene, tri
    np.testing.assert_array_equal(opened[:, 0], refresh(z)[w, 1, slot, z["i"][w], 0])
    np.savez(
        FILE,
        w=w,
        slot=slot,
        free=free[:, 1:].reshape(-1, 3, 8),
        wall=wall[:, 1:].reshape(-1, 3, 8),
        opened=opened[:, 1:].reshape(-1, 3, 8),
    )
    rows = []
    for distance, h in zip((36, 76, 150), (1, 9, 17), strict=True):
        for key, mat in (("free", free), ("wall", wall), ("open", opened)):
            ok = mat[take, h : h + 8]
            rows.append(dict(distance=distance, design=key, n=len(take), some=ok.any(1).sum(), mean=ok.mean()))
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitewhorays.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
