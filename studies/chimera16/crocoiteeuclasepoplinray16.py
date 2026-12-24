"""Project both players at scheduled reads, rejecting obstructed straight eye sweeps."""

import numpy as np
from crocoiteeuclasechallisbase16 import data, read, weave
from crocoiteeuclaselumenfield16 import rotate
from crocoiteeuclasesergegrid16 import heddle
from crocoiteeuclasevoilefuture16 import OUT
from recoverfield16 import Path, TriangleMesh, clear, rtcore_scene


def store(k):
    return OUT / ("crocoiteeuclasepoplin" + k + "-local.npz")


def main():
    _, d, *_ = data()
    a = read("data", weave)
    live = read("grid", heddle)["live"]
    i, j, v = a["i"], a["u"], a["v"]
    alt = rotate(live)
    x = a["x"].astype("f")
    steps = np.array([0, 8, 16, 32, 48, 64])
    out = {}
    rows = np.arange(len(live))[:, None]
    for tag, velocity in [
        ("drift", x[:, -1, :, 2:5] - x[:, -2, :, 2:5]),
        ("wrong", x[rows, -1, alt, 2:5] - x[rows, -2, alt, 2:5]),
        ("old", (x[:, 1, :, 2:5] - x[:, 0, :, 2:5]) / 2),
    ]:
        velocity[:, :, 2] = 0
        line = np.zeros((len(i), len(steps)), bool)
        for name, ix in d.iloc[a["r"][i]].groupby("map").indices.items():
            tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
            scene = rtcore_scene.EmbreeScene()
            mesh = TriangleMesh(scene, tri)
            group = np.unique(i[ix])
            b, p = np.where(live[group])
            r = group[b]
            start = x[r, -1, p, 2:5].copy()
            start[:, 2] += 64 - 18 * x[r, -1, p, 7]
            for h, step in enumerate(steps):
                end = start + velocity[r, p] * (float(step) / 8)
                if step:
                    bad = ~clear(scene, start, end) & (np.linalg.norm(end - start, axis=1) > 0.01)
                    end[bad] = start[bad]
                eye = np.zeros((len(live), 10, 3), "f")
                eye[r, p] = end
                origin = eye[i[ix], j[ix]]
                head = eye[i[ix], v[ix]]
                torso = head.copy()
                torso[:, 2] -= 19 - 4 * x[i[ix], -1, v[ix], 7]
                line[ix, h] = clear(scene, origin, head) | clear(scene, origin, torso)
            del scene, mesh, tri
        np.testing.assert_array_equal(line[:, 0], a["wall0"][i, j, v])
        out[tag] = line[:, 1:]
        print(tag, flush=True)
    np.savez(store("ray"), **out)


if __name__ == "__main__":
    main()
