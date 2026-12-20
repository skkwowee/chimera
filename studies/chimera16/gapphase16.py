"""Separate elapsed time and surviving counts from per-pair means and spread."""

import numpy as np
from gappool16 import main


def phase_features(d, r, x, start, total, counts):
    pairs = counts.prod(1)[:, None]
    np.testing.assert_array_equal(pairs.ravel(), np.diff(np.r_[start, len(x)]))
    avg = total / pairs
    second = np.add.reduceat(x.astype(float) ** 2, start, axis=0) / pairs
    spread = np.sqrt(np.maximum(second - avg**2, 0))
    phase = np.c_[counts, d.seconds.to_numpy()[r]]
    return dict(phase=phase, average=avg, adjusted=np.c_[phase, avg], spread=np.c_[phase, avg, spread])


if __name__ == "__main__":
    main(phase_features)
