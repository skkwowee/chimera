"""Static-world projections at current opening landmarks. No future poses."""

from pathlib import Path

import numpy as np
from crocoiteazuriteray16 import TriangleMesh, cast, clouds, degrees, rtcore_scene
from crocoitephenakiteroll16 import RAW, RAY, ROOT, development, sample
from crocoitespodumenelead16 import FILE as LEAD

FILE = ROOT / "crocoiteeuclaseray-local.npz"
MODES = ["now", "quarter", "half", "long", "self", "rival", "back", "old"]


def grid(z):
    with np.load(LEAD) as a, np.load(RAW) as b:
        s = a["s"]
        np.testing.assert_array_equal(b["s"], s)
        q, j = np.unique(np.c_[a["q"], a["j"]], axis=0).T
        path = np.concatenate((z["x"][s, 4:8], b["x"]), axis=1)
        x = path[q[:, None], 4 * j[:, None] + np.arange(5)]
    return s, q, j, x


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
    # Recent quarter second horizontal displacement, frozen vertical position.
    delta = now[:, :, :2] - path[:, 2, :, :2]
    old = path[:, 2, :, :2] - path[:, 0, :, :2]

    def project(v, t):
        x = now.copy()
        x[:, :, :2] += v * t
        return x

    poses = [now, project(delta, 1), project(delta, 2), project(delta, 3), project(delta, -2), project(old, 2)]
    indices = [(0, 0), (1, 1), (2, 2), (3, 3), (2, 0), (0, 2), (4, 4), (5, 5)]
    line = np.zeros((len(now), len(indices), 10, 10), bool)
    for name, ids in meta.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="f").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        for part in np.array_split(ids, 1 + len(ids) // 450):
            ix, u, v = np.where(pair[part])
            r = part[ix]
            for h, (a, b) in enumerate(indices):
                line[r, h, u, v] = cast(scene, fog, r, poses[a][r, u], poses[b][r, v])
        del mesh, scene, tri
        print(name, flush=True)
    with np.load(RAY) as a:
        np.testing.assert_array_equal(line[:, 0], a["line"][q, 4 * j])
    gaze = degrees(now)
    angle = degrees(poses[2])
    print(line.sum((0, 2, 3)))
    np.savez(FILE, s=s, q=q, j=j, line=line, now=now, gaze=gaze, angle=angle, pair=pair)


if __name__ == "__main__":
    main()
