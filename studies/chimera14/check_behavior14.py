"""Check feature separation, missing-label handling and round-balanced probe scoring."""

import numpy as np
import pandas as pd
from behavior14 import designs, summarize
from within_team14 import concordance


def main():
    c = np.zeros((3, 55))
    x = np.zeros((3, 10, 76))
    x[:, :, [63, 64, 74, 75]] = 1
    values = designs(c, x)
    assert not values["activity"].any() and values["group"].sum() == 120
    x[:, :, 54] = 1
    values = designs(c, x)
    assert not values["snapshot"].any() and values["activity"].sum() == 30
    d = pd.DataFrame(dict(series=np.repeat(np.arange(16), 3), demo="example", round=np.tile([1, 1, 2], 16)))
    labels = np.zeros((48, 10, 5))
    labels[::3, 1:] = -1
    pred = np.zeros((48, 10, 5, 4))
    pred[::3] = 1
    pred[1::3, 0] = 1
    table = summarize(d, np.arange(48), labels, pred)
    np.testing.assert_allclose(table.group, 0.275)
    assert (table.players == 16 * 21).all()
    # No comparisons across teams or with unlabeled players. Ties get half credit.
    y = np.array([[1, 0, -1, -1, -1, 1, 1, 1, 1, 1]] * 3)
    p = np.zeros_like(y, dtype=float)
    p[0, 0] = 1
    p[1, 1] = 1
    n, v = concordance(p, y)
    np.testing.assert_array_equal(n, [1, 1, 1])
    np.testing.assert_array_equal(v, [1.0, 0.0, 0.5])
    print("Feature separation and masked player, window, round and series aggregation passed")


if __name__ == "__main__":
    main()
