"""Compare motion history windows, horizontal obstructions and recent slowing."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from worldrelaypeekstop16 import OUT, feasible, projected_features, run


def history_frames(d):
    poses = np.empty((len(d), 5, 10, 15), np.float32)
    left = np.empty(len(d))
    for (series, demo), g in d.groupby(["series", "demo"]):
        with np.load(Path(os.environ["BRAUNITE_CACHE"]) / "crocoitefeed" / f"{series}_{demo}.npz") as f:
            ids = g.row.to_numpy()
            np.testing.assert_array_equal(f["t"][ids], g.tick)
            # crocoitefeedraw16.OFF gives -32, -16, -8, 0 and +16 ticks.
            poses[g.index] = f["x"][ids][:, [0, 1, 2, 4, 6]]
            left[g.index] = f["remaining"][ids]
    return poses, left


def movement(past):
    far, old, mid, x = past.transpose(1, 0, 2, 3)

    def advance(start, scale):
        v = (x[:, :, :3] - start[:, :, :3]) * scale
        v[:, :, 2] = 0
        v *= np.minimum(1, 65 / np.linalg.norm(v, axis=2, keepdims=True).clip(min=1))
        return v

    early = mid[:, :, :2] - old[:, :, :2]
    late = x[:, :, :2] - mid[:, :, :2]
    a, b = [np.linalg.norm(u, axis=2) for u in (early, late)]
    braking = (a >= 8) & (b < a / 2)
    turning = (a >= 4) & (b >= 4) & ((early * late).sum(2) < 0)
    v = advance(old, 1)
    recent = advance(mid, 2)
    # Assume a full stop if recent speed fell by more than half after meaningful motion.
    scale = np.where(braking, 0.0, 1.0)
    brake = recent * scale[:, :, None].astype(np.float32)
    return v, recent, advance(far, 0.5), brake, braking, turning


def projections(d, i, j, z):
    poses, left = history_frames(d)
    x = poses[:, 3]
    v, recent, long, brake, braking, turning = movement(poses[:, :4])
    moves = dict(
        raw=v,
        freeze=feasible(d, x, v),
        segment=feasible(d, x, v, floor=False),
        long=long,
        recent=recent,
        brake=brake,
        combined=feasible(d, x, brake, floor=False),
    )
    live = x[:, :, 5] > 0
    valid = live & (left[:, None] > 16) & (poses[:, 4, :, 5] > 0)
    rows = []
    for group, subset in [
        ("all", live),
        ("braking", braking),
        ("reversal", turning),
        ("segment", (v != moves["segment"]).any(2)),
    ]:
        keep = valid & subset
        for name, move in moves.items():
            err = np.linalg.norm((x[:, :, :2] + move[:, :, :2] - poses[:, 4, :, :2])[keep], axis=1)
            assert np.isfinite(err).all() and len(err)
            rows.append(dict(group=group, model=name, n=len(err), mean=err.mean(), median=np.median(err)))
    table = pd.DataFrame(rows)
    print(table.pivot(index="model", columns="group", values="mean"))
    table.to_csv(OUT / "worldrelaypeekbrake16_motion.csv", index=False, float_format="%.6f")
    return projected_features(d, i, j, z, x, list(moves), np.stack(list(moves.values()), 1))


if __name__ == "__main__":
    run(
        projections,
        [
            ("segment", "raw"),
            ("segment", "freeze"),
            ("long", "raw"),
            ("recent", "raw"),
            ("brake", "recent"),
            ("combined", "brake"),
            ("combined", "raw"),
            ("combined", "base"),
            ("recent", "base"),
        ],
        "worldrelaypeekbrake16_scores.csv",
    )
