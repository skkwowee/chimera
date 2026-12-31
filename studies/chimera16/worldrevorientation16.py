"""Regression checks for the development trigger-side winner refits."""

import numpy as np
import pandas as pd
from worldrevenge16 import OUT, killer_win


def check():
    # T occupies the first five slots. Test both labels for every trigger attacker.
    slots = np.tile(np.arange(10), 2)
    t_win = np.repeat([0, 1], 10)
    expected = np.repeat([0, 1, 1, 0], 5)
    np.testing.assert_array_equal(killer_win(t_win, slots), expected)
    np.testing.assert_array_equal(killer_win(t_win, (slots + 5) % 10), 1 - expected)

    def table(name, kind):
        return pd.read_csv(OUT / f"worldrev{name}16_{kind}.csv")

    context = table("context", "calls").query("model=='original' and scope=='all'")
    assert len(context) == 3 and (context.wins == 1210).all()
    scores = {}
    for name, n, m in [("matched", 18, 24), ("side", 69, 48), ("swap", 42, 72)]:
        s = table(name, "scores")
        c = table(name, "calls")
        assert len(s) == n and len(c) == m and (c.correct + c.errors == c.n).all()
        np.testing.assert_allclose(s.delta, s.brier - s.reference, atol=1e-10)
        assert np.isfinite(s[["low", "high", "delta"]]).all().all()
        scores[name] = s.set_index(["split", "task", "model", "ref"])
    a = scores["matched"]
    # Three vs seven parallel heads use different GPU batch shapes. Compare point scores.
    cols = ["brier", "reference"]
    np.testing.assert_allclose(a[cols], scores["side"].loc[a.index, cols], atol=1e-5)
    ref = table("matched", "calls").query("model=='integrated'")
    new = table("swap", "calls").query("control=='frequency' and model=='current'")
    np.testing.assert_allclose(ref.brier, new.brier, atol=1e-6)
    print("Trigger-side label and refit checks passed")


if __name__ == "__main__":
    check()
