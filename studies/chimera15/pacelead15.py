"""Predict an unequal roster and the direction of the lead through round end."""

import numpy as np
from pace15 import main
from swing15 import DEST


def outcomes(ticks, seconds):
    out = (ticks > 0) & (ticks <= seconds * 64)
    delta = out[:, 5:].sum(1) - out[:, :5].sum(1)
    return (delta != 0).astype(float), 0.5 + 0.5 * np.sign(delta)


def targets(h, q):
    data = np.load(DEST / "firsttick_local.npy")
    ticks = data[:, :10]
    assert len(h) == len(ticks) and (ticks[q] != 0).all() and (ticks <= data[:, 10:]).all()
    probe = np.full((4, 10), -1)
    probe[:3, 5] = 640
    probe[1, 0] = 640
    probe[2, 0] = 641
    probe[3, 1] = 1
    np.testing.assert_array_equal(outcomes(probe, 10), [[1, 0, 1, 1], [1, 0.5, 1, 0]])
    tasks = []
    for seconds in (10, 20, 30):
        uneven, lead = outcomes(ticks, seconds)
        tasks.extend([(f"unequal{seconds}", uneven), (f"lead{seconds}", lead)])
    return tasks


if __name__ == "__main__":
    main(targets, "pacelead")
