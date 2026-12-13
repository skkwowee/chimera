import numpy as np
import pandas as pd
from contrasts import effects, losses, summarize


def test_offsets_and_direction():
    d = pd.DataFrame(
        dict(
            event=["one"] * 4,
            series=[1] * 4,
            seconds=[4, 10, 12, 14],
            neural=[0.0] * 4,
            blend=[0.5] * 4,
            expanded=[0, 1, 1, 0],
        )
    )
    np.testing.assert_array_equal(losses(d).switch, [0] * 4)
    t = effects(d).iloc[0]
    assert t.outside == -0.25 and t.focus == 0.75 and t.difference == 1
    assert t.all_gain == 0.25 and t.switch_vs_blend == 0.25 and t.switch_vs_neural == 0.5


def test_event_weighting():
    v = summarize(pd.Series([-0.5, 0.25, 0.25]))
    assert v["gain"] == 0 and v["wins"] == 2
    assert v["leave_one_out"] == [-0.125, 0.25]
    assert v["interval"] == [-0.5, 0.25]


def test_zero_difference():
    d = pd.DataFrame(
        dict(
            event=["e"] * 3, series=[1] * 3, seconds=[4, 10, 12], neural=[0.5] * 3, blend=[0.5] * 3, expanded=[0, 0, 1]
        )
    )
    assert (effects(d).iloc[:, 4:] == 0).all().all()
