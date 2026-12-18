"""Compare static torso rays after independent one-second motion alternatives.

Use only t=-1.5 and -1 positions for movement. Evaluate on initially
obstructed opposing pairs surviving to t=0. Votes are uncalibrated.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from sight16 import TriangleMesh, clear, rtcore_scene


def paths(d, past, blocked):
    pred = np.zeros((*blocked.shape, 4, 4), bool)
    for name, ix in d.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        x = past[ix, -1]
        eye = x[..., :3].copy()
        eye[..., 2] += 64 - 18 * x[..., 11]
        torso = x[..., :3].copy()
        torso[..., 2] += 45 - 14 * x[..., 11]
        move = 2 * (x[..., :3] - past[ix, -2, :, :3])
        move[..., 2] = 0
        norm = np.linalg.norm(move, axis=2)
        move *= np.minimum(1, 250 / norm.clip(min=1))[..., None]
        shifts = []
        for angle in (0, 45, -45):
            u, v = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
            shift = move @ np.array([[u, v, 0], [-v, u, 0], [0, 0, 0]], np.float32)
            valid = (norm > 0) & (x[..., 5] > 0)
            for point in (eye, torso):
                valid[valid] = clear(scene, point[valid], (point + shift)[valid])
            shifts.append(shift * valid[..., None])
        shifts.append(np.zeros_like(move))
        r, a, b = np.where(blocked[ix])
        for i, left in enumerate(shifts):
            for j, right in enumerate(shifts):
                pred[ix[r], a, b, i, j] = clear(scene, (eye + left)[r, a], (torso + right)[r, b])
        del mesh, scene, tri
    return pred


def main():
    d, h, _, _ = development()
    dev, _, _ = load_forecasts()
    n = len(dev)
    np.testing.assert_array_equal(d.win[:n], dev.win)
    past = h[:n, -4:-2]
    sight = np.load(OUT / "sightpast-local.npy", mmap_mode="r")[:n, ..., 0]
    side = np.arange(10) // 5
    live = (past[..., 5] > 0).all(1)
    blocked = live[:, :, None] & live[:, None, :] & (side[:, None] != side) & ~sight[:, -3]
    pred = paths(dev, past, blocked)
    assert not pred[..., 3, 3].any()
    alive = h[:n, -1, :, 5] > 0
    r, a, b = np.where(blocked & alive[:, :, None] & alive[:, None, :])
    p = pred[r, a, b]
    y = sight[r, -1, a, b]
    labels = ["forward", "left", "right", "stop"]
    recipes = {f"{i}_{j}": p[:, u, v].astype(float) for u, i in enumerate(labels) for v, j in enumerate(labels)}
    for name, z in (("turns", p[:, :3, :3]), ("stops", p[:, ::3, ::3]), ("all", p)):
        recipes[name + "_vote"] = z.mean((1, 2))
        recipes[name + "_any"] = z.any((1, 2)).astype(float)
    rows = []
    for name, score in recipes.items():
        yes = score >= 0.5
        actual = (yes & y).sum()
        new = yes & ~p[:, 0, 0]
        rows.append(
            dict(
                mode=name,
                pairs=len(y),
                openings=y.sum(),
                predicted=yes.sum(),
                tp=actual,
                precision=actual / yes.sum() if yes.any() else np.nan,
                recall=actual / y.sum(),
                extra=new.sum(),
                extra_tp=(new & y).sum(),
                brier=((score - y) ** 2).mean(),
            )
        )
    t = pd.DataFrame(rows)
    print(t.round(6).to_string(index=False))
    t.to_csv(Path(__file__).parent / "development" / "pathbins.csv", index=False)


if __name__ == "__main__":
    main()
