"""Velocity-free sightline probes from both ends of each directed pair."""

import numpy as np
from crocoiteeuclasedimitycache16 import data
from crocoiteeuclasepoplinray16 import OUT, Path, TriangleMesh, clear, heddle, read, rtcore_scene, weave


def store(k):
    return OUT / ("crocoiteeuclasedimity" + k + "-local.npz")


def main():
    _, d, *_ = data()
    a = read("data", weave)
    live = read("grid", heddle)["live"]
    i, j, v = a["i"], a["u"], a["v"]
    x = a["x"][:, -1].astype("f")
    eye = x[:, :, 2:5].copy()
    eye[:, :, 2] += 64 - 18 * x[:, :, 7]
    offsets = np.arange(8) * np.pi / 4
    vectors = np.c_[np.cos(offsets), np.sin(offsets), offsets * 0].astype("f")
    out = np.zeros((len(i), 2, 2), "f")
    for name, ix in d.iloc[a["r"][i]].groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        group = np.unique(i[ix])
        b, p = np.where(live[group])
        r = group[b]
        start = eye[r, p]
        origin = eye[i[ix], j[ix]]
        head = eye[i[ix], v[ix]]
        torso = head.copy()
        torso[:, 2] -= 19 - 4 * x[i[ix], v[ix], 7]
        np.testing.assert_array_equal(
            clear(scene, origin, head) | clear(scene, origin, torso), a["wall0"][i[ix], j[ix], v[ix]]
        )
        for col, dist in enumerate([32, 96]):
            for shift in vectors * dist:
                free = np.zeros(live.shape, bool)
                free[r, p] = clear(scene, start, start + shift)
                left = origin + shift * free[i[ix], j[ix], None]
                right = shift * free[i[ix], v[ix], None]
                out[ix, col, 0] += clear(scene, left, head) | clear(scene, left, torso)
                out[ix, col, 1] += clear(scene, origin, head + right) | clear(scene, origin, torso + right)
        del mesh, scene, tri
        print(name, flush=True)
    np.savez(store("fan"), line=out / 8)


if __name__ == "__main__":
    main()
