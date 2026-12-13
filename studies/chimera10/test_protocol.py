from collections import Counter

import numpy as np
import pandas as pd
from evaluate import report
from extract import windows


def test_weights():
    d = pd.DataFrame(
        dict(event=["a", "a", "a", "b"], series=[1, 1, 2, 3], incumbent=[1.0, 1.0, 0.0, 0.0], candidate=[0.0] * 4)
    )
    assert report(d)["gain"] == 0.25


def test_last_live():
    p = np.zeros((71, 5, 3), dtype=np.float32)
    p[:, :2, 2] = 1
    p[12, 1, 0] = 101
    p[13:, 1, 2] = 0
    counts = Counter()
    rows = list(windows(p, 0, 64 * 35, counts))
    assert rows[0][:4] == (4, 1, True, 2)
    assert rows[1][:4] == (6, 0, True, 2)
    assert counts["too_few"] == 12


def test_end_and_threshold():
    p = np.zeros((71, 5, 3), dtype=np.float32)
    p[:, :2, 2] = 1
    p[10, 1, 0] = 100
    p[11:, 1, 0] = 999
    rows = list(windows(p, 0, 64 * 5, Counter()))
    assert len(rows) == 1 and rows[0][:4] == (4, 0, False, 2)
    p[10, 1, 0] = np.nan
    counts = Counter()
    assert not list(windows(p, 0, 64 * 5, counts))
    assert counts["missing_future"] == 1


def test_timing_bias_and_centered_error():
    from clock_effects import breakdown

    d = pd.DataFrame(
        dict(
            event=["a", "a", "b"],
            expanded=[0, 1, 1],
            neural=[1.0, 0.0, 0.0],
            blend=[0.5, 0.5, 1.0],
            alive=[5, 5, 5],
            full=[True] * 3,
        )
    )
    r = breakdown(d)
    assert r["bias_gain"] == 0.5
    assert r["centered_gain"] == 0.375
    assert r["gain"] == 0.875


def test_blend_components():
    from components import per_window

    data = pd.DataFrame(dict(neural=[0.0, 1.0, 0.5], blend=[0.5, 0.5, 0.5], expanded=[1, 1, 0]))
    m = per_window(data)
    np.testing.assert_allclose(m.linear, [0.0, 1.0, 0.25])
    np.testing.assert_allclose(m.averaging, [0.25, 0.25, 0.0])
    np.testing.assert_allclose(m.component, [0.5, -0.5, 0.0])
    np.testing.assert_allclose(m.gain, [0.75, -0.25, 0.0])
