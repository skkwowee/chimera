"""Validate partial direction labels and compare against neutral and shuffled controls."""

import sys

import numpy as np
import pandas as pd
from checkactorside15 import main as compare
from proxy15 import MODES, build, labels
from swing15 import DEST, load_forecasts, partition


def check():
    from features14 import development

    d, h, r, y = development()
    dev, truth, _ = load_forecasts()
    np.testing.assert_array_equal(y[: len(dev)], truth)
    idx, delta, full, eligible = build(d, h, r, y)
    assert eligible.sum() == 3952 and (eligible & full).sum() == 1909
    assert (y[eligible] == 1).all() and (idx[eligible] >= 0).all()
    np.testing.assert_array_equal(labels(np.array([-100, -50, 50, 100]), "soft"), [0, 0.25, 0.75, 1])
    for mode in MODES[1:]:
        np.testing.assert_allclose(labels(delta[eligible], mode) + labels(-delta[eligible], mode), 1)
    rows = []
    for fold in range(8):
        train, test = partition(d, fold)
        extra = train[eligible[train]]
        direct = train[np.isin(y[train], [0, 2])]
        assert not np.intersect1d(idx[extra], test).size
        assert np.isin(idx[extra], train).all()
        rows.append(
            dict(
                fold=fold,
                primary=len(direct),
                full_primary=full[direct].sum(),
                partial=len(extra),
                full_partial=full[extra].sum(),
            )
        )
    actual = pd.DataFrame(rows)
    pd.testing.assert_frame_equal(actual, pd.read_csv(DEST / "proxy_coverage.csv"))
    print("Fold exclusion, label symmetry and coverage passed")
    print(actual.sum().to_string())


if __name__ == "__main__":
    check()
    if "--test" not in sys.argv:
        compare("proxy", MODES, comparisons={"off": MODES[1:], "neutral": MODES[3:], "shuffle": MODES[3:]})
