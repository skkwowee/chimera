"""Fixed probability bins and operating point for conditional development and confirmation diagnostics."""

import numpy as np
import pandas as pd


def weights(frame):
    keys = ["series", "demo", "round"]
    count = frame.groupby(keys).series.transform("size")
    rounds = frame.drop_duplicates(keys).groupby("series").size()
    w = 1 / (count * frame.series.map(rounds) * len(rounds))
    np.testing.assert_allclose(w.sum(), 1)
    return w.to_numpy()


def reliability(d, y, control, candidate):
    totals = []
    bins = []
    for task in ["swing", "direction"]:
        take = (y < 3) if task == "swing" else np.isin(y, [0, 2])
        truth = (y[take] != 1) if task == "swing" else (y[take] == 2)
        frame = d.loc[take]
        w = weights(frame)
        for label, forecast in [("control", control), ("candidate", candidate)]:
            if task == "swing":
                p = forecast["endpoint"][take].astype(float)
                denom = p[:, :3].sum(1)
                prob = np.divide(p[:, 0] + p[:, 2], denom, out=np.full_like(denom, 0.5), where=denom > 0)
            else:
                prob = forecast["direction"][take, 1].astype(float)
            assert np.isfinite(prob).all() and ((prob >= 0) & (prob <= 1)).all()
            called = prob > 0.5
            hit = w @ (truth & called)
            positive = w @ truth
            rate = w @ called
            gap = 0.0
            group = np.minimum((prob * 5).astype(int), 4)
            for i in range(5):
                sel = group == i
                if not sel.any():
                    continue
                share = w[sel].sum()
                pred = np.average(prob[sel], weights=w[sel])
                actual = np.average(truth[sel], weights=w[sel])
                gap += share * abs(pred - actual)
                bins.append(
                    dict(
                        task=task,
                        model=label,
                        low=i / 5,
                        high=(i + 1) / 5,
                        windows=int(sel.sum()),
                        series=frame.loc[sel, "series"].nunique(),
                        weight=share,
                        predicted=pred,
                        observed=actual,
                    )
                )
            totals.append(
                dict(
                    task=task,
                    model=label,
                    windows=len(frame),
                    series=frame.series.nunique(),
                    brier=w @ ((prob - truth) ** 2),
                    accuracy=w @ (called == truth),
                    prevalence=positive,
                    called=rate,
                    precision=hit / rate if rate else np.nan,
                    recall=hit / positive if positive else np.nan,
                    mean_prediction=w @ prob,
                    calibration_gap=gap,
                )
            )
    return {"reliability": pd.DataFrame(totals), "bins": pd.DataFrame(bins)}
