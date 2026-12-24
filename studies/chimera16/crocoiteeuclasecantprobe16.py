"""Project short-window lateral motion with fixed braking alternatives, no future coordinates."""

from pathlib import Path

import numpy as np
from crocoiteeuclasecanthistory16 import data, flint, read, store
from crocoiteeuclaselumenfield16 import rotate
from sight16 import TriangleMesh, clear, rtcore_scene


def speeds(x):
    slots = [32, 24, 16, 12, 8, 6, 4, 3, 2, 1, 0]

    def v(start, end):
        vel = (x[:, end, :, 2:5] - x[:, start, :, 2:5]) * (64 / (slots[start] - slots[end]))
        vel[:, :, 2] = 0
        return vel * (250 / np.linalg.norm(vel, axis=2, keepdims=True).clip(250))

    return dict(one=v(-2, -1), two=v(-3, -1), four=v(-5, -1), eight=v(4, -1), old=v(4, 6), past=v(2, 4))


def main():
    b, d, src, n, f, a, count, route = data()
    live = f["live"]
    p = read("probe", flint)
    i, j, h = p["i"], p["j"], p["h"]
    x = read("history", store)["x"]
    pos = x[:, -1, :, 2:5]
    eye = pos.copy()
    eye[:, :, 2] += 64 - 18 * x[:, -1, :, 7]
    body = pos.copy()
    body[:, :, 2] += 45 - 14 * x[:, -1, :, 7]
    velocity = speeds(x)
    alt = rotate(live)
    v = velocity["four"]
    before = velocity["old"]
    delta = (v - before) * 0.75
    velocity["trend"] = v + delta
    velocity["trend"] *= 250 / np.linalg.norm(velocity["trend"], axis=2, keepdims=True).clip(250)
    velocity["swap"] = v[np.arange(len(v))[:, None], alt]
    velocity["reverse"] = -v
    out = {}
    grid = np.array([4, 8, 16, 32, 48], "f") / 64
    for name, ix in d.iloc[n["r"][i]].groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        row = i[ix]
        g, t = j[ix], h[ix]
        start = eye[row, g]
        end = eye[row, t]
        torso = body[row, t]
        for tag, vel in velocity.items():
            if tag == "past":
                continue
            if tag not in out:
                out[tag] = np.zeros((len(i), len(grid)), bool)
            for index, dt in enumerate(grid):
                left = vel[row, g]
                right = vel[row, t]
                u = start + left * dt
                w = end + right * dt
                can = clear(scene, u, w) | clear(scene, u, torso + right * dt)
                can &= clear(scene, start, u) | (np.linalg.norm(left, axis=1) < 1)
                can &= clear(scene, end, w) | (np.linalg.norm(right, axis=1) < 1)
                out[tag][ix, index] = can
        del mesh, scene, tri
        print(name)
    np.testing.assert_array_equal(out["eight"], p["both"])
    np.savez(store("probe"), **out)


if __name__ == "__main__":
    main()
