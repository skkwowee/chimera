"""Project capped 125/250 ms motion with eye-segment clearance.
Hold obstructed movers at the last clear sampled pose."""

from pathlib import Path

import numpy as np
from crocoiteeuclaseray16 import ROOT, TriangleMesh, cast, clouds, degrees, development, grid, rtcore_scene, sample
from crocoitefeedray16 import clear, eye

FILE = ROOT / "crocoiteeuclasepathwall-local.npz"


def main():
    z = sample()
    d = development()[0]
    s, q, j, path = grid(z)
    now = path[:, -1]
    meta = d.iloc[z["r"][s[q]]].reset_index(drop=True)
    meta["seconds"] = (z["t"][s[q]] + 32 * (1 + j) - z["start"][s[q]]) / 64
    fog = clouds(meta)
    live = now[:, :, 5] > 0
    pair = live[:, :, None] & live[:, None, :] & (np.arange(10)[:, None] // 5 != np.arange(10) // 5)
    line = np.zeros((len(now), 10, 10, 10), bool)
    stopped = np.zeros((len(now), 3, 3, 10), bool)
    angle = np.zeros_like(line, dtype="f")
    for name, ids in meta.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="f").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        for part in np.array_split(ids, 1 + len(ids) // 450):
            ix, u, v = np.where(pair[part])
            r = part[ix]
            start = now[part]
            angle[part, 0] = degrees(start)
            line[r, 0, u, v] = cast(scene, fog, r, start[ix, u], start[ix, v])
            for h, width in enumerate((2, 1, 4)):
                delta = (start[:, :, :2] - path[part, -1 - width, :, :2]) * (2 / width)
                delta *= np.minimum(1, 64 / np.linalg.norm(delta, axis=2, keepdims=True).clip(1))
                pose = start.copy()
                blocked = np.zeros_like(start[:, :, 0], dtype=bool)
                for t in range(3):
                    step = pose.copy()
                    step[:, :, :2] += delta
                    a, b = np.where(live[part] & ~blocked & (np.linalg.norm(delta, axis=2) > 0.01))
                    blocked[a, b] = ~clear(scene, eye(pose[a, b]), eye(step[a, b]))
                    pose[~blocked] = step[~blocked]
                    stopped[part, h, t] = blocked
                    k = 1 + 3 * h + t
                    angle[part, k] = degrees(pose)
                    line[r, k, u, v] = cast(scene, fog, r, pose[ix, u], pose[ix, v])
        del mesh, scene, tri
        print(name, flush=True)
    print(line.sum((0, 2, 3)), stopped.sum((0, 3)))
    np.savez(FILE, s=s, q=q, j=j, line=line, angle=angle, stopped=stopped)


if __name__ == "__main__":
    main()
