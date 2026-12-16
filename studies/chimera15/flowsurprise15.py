"""Ask whether an unexpected approach in the preceding five seconds predicts advantage."""

import numpy as np
from flowimpact15 import main


def history(d, h, idx, lab):
    previous = np.full(len(d), -1, dtype=int)
    rows = np.flatnonzero(idx >= 0)
    previous[idx[rows]] = rows
    np.testing.assert_array_equal(previous[idx[rows]], rows)
    end = idx[rows]
    np.testing.assert_array_equal(h[rows, -1], h[end, 6])
    actual = np.zeros((len(d), 10))
    actual[end] = lab[rows]
    complete = (h[:, -1, :, 5] > 0).all(1) & (previous >= 0)
    assert (actual[complete] >= 0).all()
    assert (d.seconds.to_numpy()[complete] - d.seconds.to_numpy()[previous[complete]] == 5).all()
    return complete, previous, actual.reshape(-1, 2, 5)


def summarize(old, actual):
    expected = old.mean(2)
    # While total activity is controlled, compare how predictable the specific locations were.
    return [expected, (actual * (1 - old)).mean(2), (actual * (1 - np.roll(old, 1, axis=2))).mean(2)]


def experiment(d, h, idx, lab):
    complete, previous, actual = history(d, h, idx, lab)

    def blocks(pred, active):
        old = np.zeros_like(pred)
        old[active] = pred[previous[active]]
        assert np.isfinite(old[active]).all()
        return summarize(old, actual)

    return complete, actual.mean(2), blocks


if __name__ == "__main__":
    main(experiment)
