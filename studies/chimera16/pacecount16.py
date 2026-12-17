"""Separate the fraction of live pairs from the mean displacement of live players."""

import numpy as np
from orderparts16 import main


def recipes(h, state, full):
    live = (h[:, -1, :, 5] > 0).reshape(-1, 2, 5)
    counts = live.sum(2)
    assert counts.min() > 0
    fraction = counts.prod(1) / 25
    delta = (h[:, -1, :, :3] - h[:, -2, :, :3]).reshape(-1, 2, 5, 3)
    velocity = np.linalg.norm(delta.astype(float), axis=-1) * live / 120
    speed = np.column_stack([velocity.max(2), velocity.sum(2) / counts])
    np.testing.assert_allclose(speed[:, :2], full[:, -4:-2], atol=1e-6)
    np.testing.assert_allclose(speed[:, 2:] * fraction[:, None], full[:, -2:], atol=1e-6)
    base = np.column_stack([full[:, :-4], fraction])
    return dict(roster=base, normalized=np.column_stack([base, speed]), weighted=np.column_stack([base, full[:, -4:]]))


if __name__ == "__main__":
    main(recipes, "pacecount")
