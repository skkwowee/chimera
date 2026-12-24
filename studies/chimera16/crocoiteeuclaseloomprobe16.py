"""As-of-kill moving line probes with one and eight tick velocities at the kill."""

from pathlib import Path

import numpy as np
from crocoiteeuclaseflintpose16 import read
from crocoiteeuclaseloomlabel16 import data, store
from sight16 import TriangleMesh, clear, rtcore_scene


def main():
    b, d, src, n, f, a, count, route = data()
    z = read("anchor", store)
    p = read("pair", store)
    x = z["x"]
    u, j, g, r = [p[k] for k in ("u", "j", "g", "r")]
    pos = x[:, -1, :, 2:5]
    eye = pos[u, g].copy()
    eye[:, 2] += 64 - 18 * x[u, -1, g, 7]
    head = pos[u, j].copy()
    head[:, 2] += 64 - 18 * x[u, -1, j, 7]
    body = pos[u, j].copy()
    body[:, 2] += 45 - 14 * x[u, -1, j, 7]

    def velocity(t, ix):
        v = (pos - x[:, ix, :, 2:5]) * (64 / t)
        v[:, :, 2] = 0
        return v * (250 / np.linalg.norm(v, axis=2, keepdims=True).clip(250))

    vel = dict(one=velocity(1, -2), eight=velocity(8, 1))
    out = {}
    for name, ix in d.iloc[r].groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        start = eye[ix]
        end = head[ix]
        torso = body[ix]
        for tag, v in vel.items():
            if tag not in out:
                out[tag] = np.zeros((len(r), 5), bool)
            for index, dt in enumerate(np.array([4, 8, 16, 32, 48], "f") / 64):
                left = v[u[ix], g[ix]]
                right = v[u[ix], j[ix]]
                pt = start + left * dt
                w = end + right * dt
                can = clear(scene, pt, w) | clear(scene, pt, torso + right * dt)
                can &= clear(scene, start, pt) | (np.linalg.norm(left, axis=1) < 1)
                can &= clear(scene, end, w) | (np.linalg.norm(right, axis=1) < 1)
                out[tag][ix, index] = can
        del mesh, scene, tri
    for tag, v in vel.items():
        out[tag + "speed"] = np.c_[np.linalg.norm(v[u, g], axis=1), np.linalg.norm(v[u, j], axis=1)] / 250
    np.savez(store("probe"), **out)


if __name__ == "__main__":
    main()
