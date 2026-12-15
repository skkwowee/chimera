"""Measure agreement between a health change and count direction in the following five seconds."""

import numpy as np
import pandas as pd
from proxy15 import build
from swing15 import DEST, load_forecasts, weights


def main():
    from features14 import development

    dev, truth, _ = load_forecasts()
    d, h, r, y = development()
    np.testing.assert_array_equal(y[: len(dev)], truth)
    idx, delta, full, eligible = build(d, h, r, y)
    rows = []
    for group, roster in [("all", np.ones(len(d), bool)), ("ten", full), ("still_ten", full)]:
        i = np.flatnonzero((eligible & roster)[: len(dev)])
        j = idx[i]
        assert (j < len(dev)).all() and (j >= 0).all()
        np.testing.assert_array_equal(d.series.to_numpy()[i], d.series.to_numpy()[j])
        if group == "still_ten":
            keep = full[j]
            i, j = i[keep], j[keep]
        changed = np.isin(y[j], [0, 2])
        for threshold in (0, 25, 50):
            use = (np.abs(delta[i]) >= threshold) & changed
            frame = dev.iloc[i[use]]
            w = weights(frame)
            correct = (delta[i[use]] > 0) == (y[j[use]] == 2)
            observed = w @ correct
            truth_rate = w @ (y[j[use]] == 2)
            predicted_rate = w @ (delta[i[use]] > 0)
            chance = truth_rate * predicted_rate + (1 - truth_rate) * (1 - predicted_rate)
            by = pd.Series(w * correct).groupby(frame.series.to_numpy()).sum().to_numpy() * frame.series.nunique()
            np.testing.assert_allclose(by.mean(), observed)
            boot = np.random.default_rng(1515).choice(by, (20000, len(by))).mean(1)
            lo, hi = np.quantile(boot, [0.025, 0.975])
            rows.append(
                dict(
                    group=group,
                    minimum=threshold,
                    eligible=(np.abs(delta[i]) >= threshold).sum(),
                    next_changed=len(frame),
                    series=frame.series.nunique(),
                    agreement=observed,
                    independent=chance,
                    lower=lo,
                    upper=hi,
                )
            )
    table = pd.DataFrame(rows)
    print(table.round(4).to_string(index=False))
    table.to_csv(DEST / "proxy_next.csv", index=False)


if __name__ == "__main__":
    main()
