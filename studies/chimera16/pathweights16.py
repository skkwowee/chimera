"""Learn four motion probabilities from training players and test opening votes on unseen series."""

import numpy as np
import pandas as pd
from history16 import OUT, development, folds, load_forecasts
from pathbins16 import paths
from social16 import peer_index


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    past = h[:, -4:-2]
    sight = np.load(OUT / "sightpast-local.npy", mmap_mode="r")[:n, ..., 0]
    side = np.arange(10) // 5
    live = (past[..., 5] > 0).all(1)
    blocked = live[:n, :, None] & live[:n, None, :] & (side[:, None] != side) & ~sight[:, -3]
    pred = paths(dev, past[:n], blocked)
    alive = h[:, -1, :, 5] > 0
    r, a, b = np.where(blocked & alive[:n, :, None] & alive[:n, None, :])
    y = sight[r, -1, a, b]
    grid = pred[r, a, b]
    v = past[:, 1, :, :2] - past[:, 0, :, :2]
    speed = np.linalg.norm(v, axis=2)
    perp = v[:, :, [1, 0]].copy()
    perp[:, :, 0] *= -1
    move = v * np.minimum(2, 250 / speed.clip(min=1))[..., None]
    left = (v + perp) * np.minimum(2, 250 / speed.clip(min=1))[..., None] * 0.70710678
    right = (v - perp) * np.minimum(2, 250 / speed.clip(min=1))[..., None] * 0.70710678
    proto = np.stack([move, left, right, v * 0], 2)
    future = h[:, -1, :, :2] - past[:, 1, :, :2]
    label = ((proto - future[:, :, None]) ** 2).sum(3).argmin(2)
    yaw = np.deg2rad(past[:, 1, :, 3])
    err = np.arctan2(v[:, :, 1], v[:, :, 0]) - yaw
    sector = np.floor(((err + np.pi / 8) % (2 * np.pi)) / (np.pi / 4)).astype(int) % 8
    key = sector + 8 * np.digitize(speed, [10, 40, 80, 110])
    rows = []
    for split in ("teams", "maps"):
        weights = np.full((n, 10, 4), np.nan)
        for _, _, tr, te in folds(d, split == "maps"):
            eligible = live[tr] & alive[tr] & (speed[tr] > 0)
            counts = np.full((40, 4), 2.0)
            np.add.at(counts, (key[tr][eligible], label[tr][eligible]), 1)
            weights[te] = (counts / counts.sum(1, keepdims=True))[key[te]]
        np.testing.assert_allclose(weights.sum(2), 1)
        teammate = peer_index(live[:n])
        shift = np.take_along_axis(weights, teammate[..., None], 1)
        np.testing.assert_allclose(shift.reshape(n, 2, 5, 4).sum(2), weights.reshape(n, 2, 5, 4).sum(2))
        for name, q in (
            ("uniform", np.ones_like(weights) / 4),
            ("learned", weights),
            ("peer", shift),
            ("viewer", np.stack([weights, shift])),
            ("target", np.stack([shift, weights])),
            ("best", np.eye(4)[weights.argmax(2)]),
            ("mirrored", weights[:, :, [0, 2, 1, 3]]),
        ):
            left_q, right_q = (q[0], q[1]) if q.ndim == 4 else (q, q)
            p = (grid * left_q[r, a, :, None] * right_q[r, b, None, :]).sum((1, 2))
            loss = (p - y) ** 2
            if name == "uniform":
                ref = loss
            by = pd.Series(ref - loss).groupby(dev.series.to_numpy()[r]).mean()
            rows.append(
                dict(
                    split=split,
                    mode=name,
                    pairs=len(r),
                    actual=y.mean(),
                    predicted=p.mean(),
                    brier=loss.mean(),
                    better=(by > 0).sum(),
                )
            )
    t = pd.DataFrame(rows)
    print(t.to_string(index=False))
    t.to_csv(OUT / "pathweights.csv", index=False)


if __name__ == "__main__":
    main()
