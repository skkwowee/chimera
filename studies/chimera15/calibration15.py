"""Evaluate the six-seed change blend by observed activity and probability bin."""

import numpy as np
import pandas as pd
from compare15 import data
from focus15 import groups
from sequence15 import EPOCHS
from swing15 import DEST, score, weights


def main():
    from features14 import development

    frame, y, base, valid = data()
    d, h, _, _ = development()
    pd.testing.assert_frame_equal(frame, d.loc[frame.index, frame.columns], check_dtype=False)
    q = np.concatenate([np.load(DEST / f"{k}-17-1-1.npy") for k in ["rep", "seq"]])[:, EPOCHS.index(12), valid].mean(0)
    raw = (q + base) / 2
    models = {
        "pool18": base,
        "pool18_shift": base / (base + (1 - base) * np.exp(-0.2)),
        "blend": raw,
        "blend_shift": raw / (raw + (1 - raw) * np.exp(-0.1)),
    }
    rows = []
    global_w = weights(frame)
    bins = []
    for group, sel in [("all", np.ones(len(frame), bool)), *groups(h[frame.index]).items()]:
        part = frame[sel]
        w = weights(part)
        fixed = global_w[sel] / global_w[sel].sum()
        t = y[sel]
        for name, forecast in models.items():
            p = forecast[sel]
            logloss = -w @ (t * np.log(p) + (1 - t) * np.log1p(-p))
            gap = 0.0
            band = np.minimum((10 * p).astype(int), 9)
            for j in np.unique(band):
                take = band == j
                mass = w[take].sum()
                actual = w[take] @ t[take] / mass
                mean = w[take] @ p[take] / mass
                gap += mass * abs(mean - actual)
                bins.append(
                    dict(group=group, model=name, bin=j, windows=take.sum(), mass=mass, prediction=mean, actual=actual)
                )
            rows.append(
                dict(
                    group=group,
                    model=name,
                    fixed_mean=fixed @ p,
                    fixed_actual=fixed @ t,
                    logloss=logloss,
                    gap=gap,
                    **score(part, t, p),
                )
            )
    table = pd.DataFrame(rows)
    detail = pd.DataFrame(bins)
    np.testing.assert_allclose(detail.groupby(["group", "model"]).mass.sum(), 1)
    ref = pd.read_csv(DEST / "six_change.csv").set_index("recipe")
    np.testing.assert_allclose(table.iloc[3].brier, ref.loc["mix0.5_shift0.1", "brier"])
    table.to_csv(DEST / "calibration.csv", index=False)
    detail.to_csv(DEST / "calibration_bins.csv", index=False)
    print(
        table[table.group.isin(["all", "ten", "both"])][
            ["group", "model", "fixed_mean", "fixed_actual", "mean", "prevalence"]
        ]
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
