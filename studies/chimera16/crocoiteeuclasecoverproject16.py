"""At kill feed, project each responder against the known shooter.
Freeze visibility state at the last earlier sample and stop obstructed paths."""

from pathlib import Path

import numpy as np
from crocoiteeuclasecoverfeed16 import FILE as FEED
from crocoiteeuclasecoverfeed16 import RAW, ROOT, development, sample
from crocoiteeuclaseray16 import TriangleMesh, cast, clouds, degrees, rtcore_scene
from crocoitefeedray16 import clear, eye

FILE = ROOT / "crocoiteeuclasecoverproject-local.npz"


def main():
    z = sample()
    d = development()[0]
    with np.load(FEED) as a, np.load(RAW) as f:
        q, h, s, row, w, v = a["q"], a["h"], a["s"], a["row"], a["w"], a["v"]
        x = np.concatenate([z["x"][s, 4:8], f["x"]], 1)
        now = x[q, h + 4]
        meta = d.iloc[z["r"][s[q]]].reset_index(drop=True)
        meta["seconds"] = (z["t"][s[q]] + 32 + 8 * h - z["start"][s[q]]) / 64
        fog = clouds(meta)
        result = np.zeros((len(row), 6, 4, 2, 4), "f")
        for name, ids in meta.groupby("map").indices.items():
            tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="f").reshape(-1, 3, 3)
            scene = rtcore_scene.EmbreeScene()
            mesh = TriangleMesh(scene, tri)
            idx = np.flatnonzero(np.isin(row, ids))
            r = row[idx]
            left = w[idx]
            right = v[r]
            start = now[r]
            for m, (width, speed, only) in enumerate(
                ((2, 1, 0), (1, 1, 0), (2, -1, 0), (2, 1, 1), (2, 1, 2), (4, 1, 0))
            ):
                delta = (start[:, :, :2] - x[q[r], h[r] + 4 - width, :, :2]) * (2 / width) * speed
                delta *= np.minimum(1, 64 / np.linalg.norm(delta, axis=2, keepdims=True).clip(1))
                if only:
                    delta[np.arange(len(r)), right if only == 1 else left] = 0
                pose = start.copy()
                blocked = np.zeros((len(r), 10), bool)
                for j in range(4):
                    if j:
                        step = pose.copy()
                        step[:, :, :2] += delta
                        a1, b1 = np.where(~blocked & (np.linalg.norm(delta, axis=2) > 0.01))
                        if len(a1):
                            blocked[a1, b1] = ~clear(scene, eye(pose[a1, b1]), eye(step[a1, b1]))
                        pose[~blocked] = step[~blocked]
                    angle = degrees(pose)
                    for n, (u, t) in enumerate(((left, right), (right, left))):
                        order = np.arange(len(r))
                        line = cast(scene, fog, r, pose[order, u], pose[order, t])
                        gaze = angle[order, u, t]
                        awake = pose[order, u, 14] <= 0
                        result[idx, m, j, n] = np.c_[
                            line, gaze, line * (gaze <= 45) * awake, line * np.exp(-gaze / 12) * awake
                        ]
            del mesh, scene, tri
        np.testing.assert_array_equal(result[:, 0, 0, 0, 2], a["seen"])
        np.savez(FILE, x=result, row=row, w=w)


if __name__ == "__main__":
    main()
