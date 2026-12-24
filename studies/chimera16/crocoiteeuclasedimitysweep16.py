"""Hold crosshairs fixed while moving either end of each sightline."""

import numpy as np
from crocoiteeuclasechallisbase16 import read, weave
from crocoiteeuclasedimitycache16 import data
from crocoiteeuclasedimityfan16 import store
from crocoiteeuclaseheddlefield16 import axis, project, unit
from crocoiteeuclasesergegrid16 import heddle
from recoverfield16 import Path, TriangleMesh, clear, rtcore_scene


def main():
    _, d, *_ = data()
    a = read("data", weave)
    live = read("grid", heddle)["live"]
    i, j, v = a["i"], a["u"], a["v"]

    x = a["x"].astype("f")
    steps = np.array([0, 8, 16, 32, 48, 64])
    out = {}
    gaze = axis(a["x"][:, -1])[i, j]
    vel = x[:, -1, :, 2:5] - x[:, -2, :, 2:5]
    vel[:, :, 2] = 0
    for tag, velocity in [("drift", vel), ("back", -vel), ("source", vel), ("target", vel)]:
        angle = np.zeros((len(i), len(steps)), "f")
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
                fixed = np.zeros_like(eye)
                fixed[r, p] = start
                origin = (fixed if tag == "target" else eye)[i[ix], j[ix]]
                head = (fixed if tag == "source" else eye)[i[ix], v[ix]]
                torso = head.copy()
                torso[:, 2] -= 19 - 4 * x[i[ix], -1, v[ix], 7]
                angle[ix, h] = project(gaze[ix], unit(torso - origin))
                line[ix, h] = clear(scene, origin, head) | clear(scene, origin, torso)
            del scene, mesh, tri
        np.testing.assert_array_equal(line[:, 0], a["wall0"][i, j, v])
        np.testing.assert_allclose(angle[:, 0], a["angle0"][i, j, v], atol=0.05)
        out[tag] = line[:, 1:]
        out[tag + "angle"] = angle[:, 1:]
        print(tag, flush=True)
    np.savez(store("sweep"), **out)


if __name__ == "__main__":
    main()
