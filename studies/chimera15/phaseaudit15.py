"""Measure sensitivity to forecast origin within continuing development rounds."""

import numpy as np
import pandas as pd
from dense15 import direction
from swing15 import DEST, load_forecasts
from transitions15 import targets


def main():
    from features14 import development

    d, h, r, y = development()
    dev, labels, _ = load_forecasts()
    np.testing.assert_array_equal(labels, y[: len(dev)])
    a, idx = targets(d, h, r)
    i = np.flatnonzero(idx[: len(dev)] >= 0)
    i = i[idx[idx[i]] >= 0]
    j = idx[i]
    k = idx[j]
    assert (k < len(dev)).all()
    np.testing.assert_array_equal(direction(a[i, :, 1]), y[i])
    base = y[i] != 1
    rows = []
    for s in range(0, 10):
        start = h[j, 6 + s, :, 5] > 0
        end = h[k, 6 + s, :, 5] > 0
        assert not (end & ~start).any()
        lost = (start & ~end).reshape(-1, 2, 5).sum(2)
        event = lost[:, 0] != lost[:, 1]
        if s == 0:
            np.testing.assert_array_equal(base, event)
        rows.append(
            dict(
                seconds=s / 2,
                windows=len(i),
                changed=event.sum(),
                flips=(event != base).sum(),
                retained=(event & base).sum(),
                new_events=(event & ~base).sum(),
            )
        )
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(DEST / "phaseaudit.csv", index=False)


if __name__ == "__main__":
    main()
