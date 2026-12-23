"""All ten poses before injury, no required survival time afterward.
Landmark is the reported injury. Geometry is frozen one tick earlier.
Compute walls and smoke separately. Dead slots never source a ray.
"""

from pathlib import Path

import numpy as np
from crocoiteaidcover16 import TriangleMesh, clear, clouds, eye, obscured, rtcore_scene
from crocoiteaidnet16 import ROOT, development, read

FILE = ROOT / "crocoiteonsetrays-prior-local.npz"


def sample():
    z = read()
    q = np.arange(len(z["r"]))
    live = z["x"][:, np.searchsorted(z["off"], -1), :, 5] > 0
    keep = live[q, z["i"]] & live[q, z["j"]]
    z = {k: v[keep] if k != "off" else v for k, v in z.items()}
    z.update(t=z["tick"], live=live[keep])
    return z


def cast(d, z, h):
    x = z["x"][:, np.searchsorted(z["off"], h)]
    meta = d.iloc[z["r"]].reset_index(drop=True)
    meta["seconds"] = (z["t"] + h - z["start"]) / 64
    smoke = clouds(meta)
    alive = x[:, :, 5] > 0
    ok = alive[:, None, :] & alive[:, :, None] & ~np.eye(10, dtype=bool)
    eyes = eye(x)
    body = x[:, :, :3].copy()
    body[:, :, 2] += 45 - 14 * x[:, :, 11]
    wall = np.zeros_like(ok)
    veil = np.zeros_like(ok)
    for name, ids in meta.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        r, i, j = np.where(ok[ids])
        b = ids[r]
        start = eyes[b, i]
        top = eyes[b, j]
        end = body[b, j]
        head = clear(scene, start, top)
        torso = clear(scene, start, end)
        seen = (head & ~obscured(smoke, b, start, top)) | (torso & ~obscured(smoke, b, start, end))
        wall[b, i, j] = ~(head | torso)
        veil[b, i, j] = (head | torso) & ~seen
        del mesh, scene, tri
    return np.stack([ok & ~wall & ~veil, veil], 3)


def main():
    d = development()[0]
    z = sample()
    rays = np.stack([cast(d, z, h) for h in (-32, -16, -1)], 1)
    print("injuries", len(rays), "rounds", len(np.unique(z["r"])), "clear and obscured", rays.sum((0, 1, 2, 3)))
    np.savez(FILE, **{k: z[k] for k in ("r", "t", "i", "j")}, rays=rays)


if __name__ == "__main__":
    main()
