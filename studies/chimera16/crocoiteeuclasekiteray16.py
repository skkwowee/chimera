"""Ray tests to a stationary virtual player at the last observed dropper position."""

from pathlib import Path

import numpy as np
from crocoiteeuclaseirischase16 import OUT, data
from crocoitefeedray16 import TriangleMesh, clear, clouds, eye, obscured, rtcore_scene

FILE = OUT / "crocoiteeuclasekiteray-local.npz"


def scene_for(name):
    tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
    scene = rtcore_scene.EmbreeScene()
    mesh = TriangleMesh(scene, tri)
    return scene, tri, mesh


def cast(scene, fog, rows, source, target):
    start = eye(source)
    top = eye(target)
    body = target[:, :3].copy()
    body[:, 2] += 45 - 14 * target[:, 11]
    a = clear(scene, start, top)
    b = clear(scene, start, body)
    visible = (a & ~obscured(fog, rows, start, top)) | (b & ~obscured(fog, rows, start, body))
    return visible, a | b


def main():
    b, z, d, active, path = data()
    s = path["s"]
    h = np.array([-16, 0, 16, 32])
    rows = np.repeat(s, len(h))
    stamp = np.tile(h, len(s))
    x = z["x"][rows, np.searchsorted(z["off"], stamp)]
    live = x[:, :, 5] > 0
    dummy = np.zeros_like(x[:, 0])
    dummy[:, :3] = np.repeat(path["point"], len(h), axis=0)
    meta = d.iloc[z["r"][rows]].reset_index(drop=True)
    meta["seconds"] = (z["t"][rows] + stamp - z["start"][rows]) / 64
    fog = clouds(meta)
    out = np.zeros((*live.shape, 2), bool)
    for name, ids in meta.groupby("map").indices.items():
        scene, tri, mesh = scene_for(name)
        r, j = np.where(live[ids])
        u = ids[r]
        out[u, j] = np.stack(cast(scene, fog, u, x[u, j], dummy[u]), 1)
        del mesh, scene, tri
    print(live.sum(), out.sum((0, 1)))
    np.savez(FILE, s=s, h=h, view=out.reshape(len(s), len(h), 10, 2))


if __name__ == "__main__":
    main()
