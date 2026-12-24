"""Use only current and past poses to probe impending sightlines in the static map."""

from pathlib import Path

import numpy as np
from crocoiteeuclasecleatcount16 import relay
from crocoiteeuclaseflintpose16 import data, read, store
from crocoiteeuclaselumenfield16 import rotate
from sight16 import TriangleMesh, clear, rtcore_scene


def main():
    b, d, src, n, f, a, count, route = data()
    live = f["live"]
    off = np.arange(10) // 5
    i, j, h = np.where(live[:, :, None] & live[:, None, :] & (off[:, None] != off))
    x = n["x"].astype("f")
    pos = x[:, -1, :, 2:5]
    eye = pos.copy()
    eye[:, :, 2] += 64 - 18 * x[:, -1, :, 7]
    body = pos.copy()
    body[:, :, 2] += 45 - 14 * x[:, -1, :, 7]
    vel = (pos - x[:, -2, :, 2:5]) * 8
    vel[:, :, 2] = 0
    vel *= 250 / np.linalg.norm(vel, axis=2, keepdims=True).clip(250)
    lag = (x[:, -3, :, 2:5] - x[:, 0, :, 2:5]) * 4
    lag[:, :, 2] = 0
    lag *= 250 / np.linalg.norm(lag, axis=2, keepdims=True).clip(250)
    alt = rotate(live)
    fake = vel[np.arange(len(live))[:, None], alt]
    gap = body[i, h] - eye[i, j]
    length = np.linalg.norm(gap, axis=1).clip(1)
    u = gap / length[:, None]
    normal = np.c_[-u[:, 1], u[:, 0], np.zeros(len(i), "f")]

    def motion(v):
        return np.c_[np.linalg.norm(v, axis=1), (u * v).sum(1), (normal * v).sum(1), abs((normal * v).sum(1))] / 250

    out = dict(
        i=i,
        j=j,
        h=h,
        kin=np.c_[motion(vel[i, j]), motion(vel[i, h]), motion(vel[i, h] - vel[i, j]), length / 1000],
        smoke=read("ray", relay)["smoke0"][i, j, h],
    )
    grid = np.array([4, 8, 16, 32, 48], "f") / 64
    for name, ix in d.iloc[n["r"][i]].groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        row = i[ix]
        g, v = j[ix], h[ix]
        start = eye[row, g]
        end = eye[row, v]
        torso = body[row, v]

        def probe(tag, first, second, start=start, end=end, torso=torso, ix=ix, scene=scene):
            if tag not in out:
                out[tag] = np.zeros((len(i), len(grid)), bool)
            for index, t in enumerate(grid):
                p = start + first * t
                q = end + second * t
                can = clear(scene, p, q) | clear(scene, p, torso + second * t)
                if np.ndim(first):
                    can &= clear(scene, start, p) | (np.linalg.norm(first, axis=1) < 1)
                if np.ndim(second):
                    can &= clear(scene, end, q) | (np.linalg.norm(second, axis=1) < 1)
                out[tag][ix, index] = can

        left, right = vel[row, g], vel[row, v]
        probe("both", left, right)
        probe("actor", left, 0.0)
        probe("enemy", 0.0, right)
        probe("back", -left, -right)
        probe("lag", lag[row, g], lag[row, v])
        probe("swap", fake[row, g], fake[row, v])
        probe("plus", normal[ix] * 180, normal[ix] * 180)
        probe("minus", -normal[ix] * 180, -normal[ix] * 180)
        del probe, mesh, scene, tri
        print(name, len(ix))
    np.savez(store("probe"), **out)


if __name__ == "__main__":
    main()
