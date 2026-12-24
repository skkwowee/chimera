"""Static wall probes for simultaneous forward diagonal eye sweeps on both sides of every potential opponent."""

import numpy as np
from crocoiteeuclasearlesfit16 import data, pairs, path, read, store, weave
from recoverfield16 import Path, TriangleMesh, clear, rtcore_scene


def main():
    _, d, *_ = data()
    a = read("data", weave)
    i, u, v = a["i"], a["u"], a["v"]
    x = a["x"][:, -1]
    eye = x[:, :, 2:5].astype("f").copy()
    eye[:, :, 2] += 64 - 18 * x[:, :, 7]
    out = np.zeros((len(i), 3, 2, 2), bool)
    e, rev, *_ = pairs(a)
    back = np.empty_like(i)
    back[e], back[rev] = rev, e
    f = read("diagonal", store)["free"]
    for name, ix in d.iloc[a["r"][i]].groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        origin = eye[i[ix], u[ix]]
        head = eye[i[ix], v[ix]]
        torso = head.copy()
        torso[:, 2] -= 19 - 4 * x[i[ix], v[ix], 7]
        np.testing.assert_array_equal(
            clear(scene, origin, head) | clear(scene, origin, torso), a["wall0"][i[ix], u[ix], v[ix]]
        )
        direction = head - origin
        side = np.c_[-direction[:, 1], direction[:, 0], np.zeros(len(ix), "f")]
        side /= np.maximum(1, np.linalg.norm(side, axis=1, keepdims=True))
        for j, radius in enumerate([32, 72, 128]):
            for h, sign in enumerate([-1, 1]):
                forward = np.c_[side[:, 1], -side[:, 0], side[:, 2]]
                probe = origin + (forward + sign * side) * (radius * 0.70710678)
                np.testing.assert_array_equal(clear(scene, origin, probe), f[ix, j, h])
                for t, s in enumerate([-1, 1]):
                    shift = (forward + s * side) * (radius * 0.70710678)
                    mask = f[ix, j, h] & f[back[ix], j, t]
                    out[ix, j, h, t] = mask & (clear(scene, probe, head - shift) | clear(scene, probe, torso - shift))
        print(name, len(ix), flush=True)
        del scene, mesh, tri
    np.savez(path("double"), line=out)


if __name__ == "__main__":
    main()
