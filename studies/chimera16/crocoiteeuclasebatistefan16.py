"""Position-only edge proximity from lateral apertures around both players."""

import numpy as np
from crocoiteeuclasebatistefit16 import bob, data, read, store
from recoverfield16 import Path, TriangleMesh, clear, rtcore_scene


def main():
    _, d, *_ = data()
    o, t = [read(k, bob) for k in ["data", "task"]]
    g = read("ray", store)
    m = t["ally"]
    i, j, u = [t[k][m] for k in ["i", "j", "u"]]
    x = o["x"].astype("f")

    def head(h):
        a = x[i, 64, h, 2:5].copy()
        a[:, 2] += 64 - 18 * x[i, 64, h, 7]
        return a

    a, b = head(u), head(j)
    c = b.copy()
    c[:, 2] -= 19 - 4 * x[i, 64, j, 7]
    angle = np.arange(16) * np.pi / 8
    vec = np.c_[np.cos(angle), np.sin(angle), angle * 0]
    step = (np.array([24, 64, 120])[:, None, None] * vec).astype("f").reshape(-1, 3)
    out = {}
    for key in ["personal", "source"]:
        out[key] = np.zeros((len(i), 3))
    for name, ix in d.iloc[o["r"][i]].groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        row = np.repeat(ix, len(step))
        offset = np.tile(step, (len(ix), 1))
        for key, anchor in [("personal", b), ("source", a)]:
            path = clear(scene, anchor[row], anchor[row] + offset)
            origin = a[row] + offset * (key == "source")
            direct = clear(scene, origin, b[row] + offset * (key == "personal")) | clear(
                scene, origin, c[row] + offset * (key == "personal")
            )
            out[key][ix] = (path & (direct != g["now"][row, 0])).reshape(len(ix), 3, 16).mean(2)
        del mesh, scene, tri
    np.savez(store("fan"), **out)


if __name__ == "__main__":
    main()
