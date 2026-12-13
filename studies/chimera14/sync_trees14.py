"""Measure within-side speed and posture co-variation at two time scales."""

import numpy as np
from features14 import OUT, development
from search14 import SYNC_TREES, run


def synchrony(h):
    n = len(h)
    live = (h[:, -1, :, 5] > 0).reshape(n, 1, 2, 5, 1)
    count = live.sum(3)
    assert (count > 0).all()
    speed = np.linalg.norm(np.diff(h[..., :3], axis=1), axis=-1)
    turn = np.abs((np.diff(h[..., 3], axis=1) + 180) % 360 - 180)
    x = np.stack([speed, turn, h[:, 1:, :, 10], h[:, 1:, :, 11], (speed > 10).astype(float)], -1)
    x = x.reshape(n, 16, 2, 5, 5)
    parts = []
    for span in [4, 16]:
        z = x[:, -span:]
        team = (z * live).sum(3) / count
        independent = z - z.mean(1, keepdims=True)
        # Average temporal covariance across distinct active teammates.
        residual = independent * live
        cov = (residual.sum(3) ** 2 - (residual**2).sum(3)) / np.maximum(count * (count - 1), 1)
        dispersion = (((z - team[:, :, :, None, :]) ** 2) * live).sum(3) / count
        for stat in [cov.mean(1), dispersion.mean(1), team.std(1), team[:, -1] - team[:, 0]]:
            parts.extend([stat.reshape(n, -1), stat[:, 0] - stat[:, 1]])
    result = np.column_stack(parts).astype(np.float32)
    assert np.isfinite(result).all()
    return result


if __name__ == "__main__":
    path = OUT / "sync_features.npz"
    if not path.exists():
        d, h, _, _ = development()
        with np.load(OUT / "activity_features.npz") as features:
            assert len(d) == len(features["state"])
            np.savez(path, **features, sync=synchrony(h))
    run(tuple(SYNC_TREES), "sync_trees", path.name)
