"""Verify the scene refit, omission sensitivity and activity-specific calibration."""

import numpy as np
import pandas as pd
from candidate15 import construct
from focus15 import groups
from robust15 import omit, outcomes
from sixscene15 import change, predictions, update
from swing15 import DEST, load_forecasts, weights


def main():
    from features14 import ROOT

    d, y, m = load_forecasts()
    ref = m["candidate"]
    a = np.load(DEST / "refitscene-marginal.npy")
    orig = np.concatenate([np.load(DEST / f"{k}-marginal.npy") for k in ("scene", "repeatscene")])
    print("Max refit difference", np.abs(orig - a).max())
    np.testing.assert_allclose(orig, a, rtol=0, atol=1e-6)
    old = construct(ref)
    models = {
        "pool18": ref["endpoint"].astype(float),
        "offsets": old["offsets"],
        "selected": old["both"],
        "six": update(old["both"], predictions()),
    }
    losses = {k: outcomes(p, y, ref if k == "pool18" else None) for k, p in models.items()}
    table = omit(d, y, losses, "six", ("pool18", "offsets", "selected"))
    table = table[table.task != "direction"]
    expected = pd.read_csv(DEST / "sixscene_endpoint.csv").query("recipe=='six'").set_index("control_name")
    for k in expected.index:
        np.testing.assert_allclose(
            table.query("task=='endpoint' and reference==@k").series_gain, expected.loc[k, "gain"]
        )
    table.to_csv(DEST / "sixscene_omit.csv", index=False)
    print(table[["task", "reference", "omit", "groups", "positive", "minimum"]].round(7).to_string(index=False))
    valid = y < 3
    f = d[valid]
    h = np.load(ROOT / "history.npy", mmap_mode="r")[valid]
    y = (y[valid] != 1).astype(float)
    w = weights(f)
    rows = []
    bins = []
    for name, use in {"all": np.ones(len(y), bool), **groups(h)}.items():
        t = y[use]
        wt = w[use] / w[use].sum()
        for key, p in models.items():
            q = change(p)[valid][use]
            band = np.minimum((q * 10).astype(int), 9)
            gap = 0
            for j in np.unique(band):
                take = band == j
                mass = wt[take].sum()
                pred = wt[take] @ q[take] / mass
                actual = wt[take] @ t[take] / mass
                gap += mass * abs(pred - actual)
                bins.append(
                    dict(group=name, model=key, bin=j, mass=mass, windows=take.sum(), prediction=pred, observed=actual)
                )
            rows.append(
                dict(
                    group=name,
                    model=key,
                    windows=len(t),
                    brier=wt @ (q - t) ** 2,
                    mean=wt @ q,
                    observed=wt @ t,
                    gap=gap,
                )
            )
    summary = pd.DataFrame(rows)
    detail = pd.DataFrame(bins)
    np.testing.assert_allclose(detail.groupby(["group", "model"]).mass.sum(), 1)
    summary.to_csv(DEST / "sixscene_calibration.csv", index=False)
    detail.to_csv(DEST / "sixscene_bins.csv", index=False)
    print(summary.query("group=='all' or model=='six'").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
