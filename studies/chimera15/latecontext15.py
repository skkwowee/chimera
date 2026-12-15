"""Decompose late misses and stable errors by pre-forecast player activity."""

import numpy as np
import pandas as pd
from latecurve15 import data
from swing15 import DEST


def main():
    from features14 import development

    d, changed, late, w, models = data(False)
    frame, h, _, _ = development()
    pd.testing.assert_frame_equal(d, frame.loc[d.index, d.columns], check_dtype=False)
    x = h[d.index]
    active = x[:, -1, :, 5] > 0
    ten = active.all(1)
    displacement = np.linalg.norm(x[:, -1, :, :3] - x[:, -3, :, :3], axis=-1)
    movers = ((displacement >= 100) & active).sum(1)
    many = movers * 2 >= active.sum(1)
    recent = ((x[:, -5, :, 5] > 0) & ~active).any(1)
    rows = []
    for axis, groups in [("roster_motion", ten.astype(int) * 2 + many), ("recent", recent.astype(int))]:
        for group in np.unique(groups):
            use = groups == group

            def rate(a, mask=use):
                return np.average(a[mask], weights=w[mask])

            q = models["control"]
            p = models["both"]
            rows.append(
                dict(
                    axis=axis,
                    group=group,
                    windows=use.sum(),
                    series=d[use].series.nunique(),
                    mass=w[use].sum(),
                    late_windows=(use & late).sum(),
                    change_rate=rate(changed),
                    late_rate=rate(late),
                    late_recall=rate(q > 0.5, use & late),
                    timing_recall=rate(p > 0.5, use & late),
                    false_alarm=rate(q > 0.5, use & ~changed),
                    timing_false_alarm=rate(p > 0.5, use & ~changed),
                    miss_share=w[use & late & (q <= 0.5)].sum() / w[late & (q <= 0.5)].sum(),
                    gain=rate((q - changed) ** 2 - (p - changed) ** 2),
                )
            )
    table = pd.DataFrame(rows)
    np.testing.assert_allclose(table.groupby("axis")[["mass", "miss_share"]].sum(), 1)
    table.to_csv(DEST / "latecontext.csv", index=False)
    print(table.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
