"""Audit out-of-fold winner gains without refitting or selecting any model.

Reweight separately within each phase, and report full-cohort contributions
for additivity. Leave-one-series-out ranges omit series only from scoring.
The prior-bin decomposition splits the Brier gain into terms due to mean
forecast shifts within fixed prior probability deciles and the remaining
within-bin adjustments. It uses observed shifts without fitting labels.
Neither component is a deployable recalibrator.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from order16 import interval, score, weights


def audit(frame, p, q, contribution):
    w = weights(frame)
    y = frame.win.to_numpy(dtype=float)
    delta = q - p
    residual = y - p
    gain = (p - y) ** 2 - (q - y) ** 2
    groups = pd.Series(gain).groupby([frame[k].to_numpy() for k in ("series", "demo", "round")]).mean()
    by_series = groups.groupby(level=0).mean()
    np.testing.assert_allclose(by_series.mean(), w @ gain, atol=1e-12)
    loo = (by_series.sum() - by_series) / (len(by_series) - 1)
    assert len(loo) == 16
    bins = np.minimum((10 * p).astype(int), 9)
    mass = np.bincount(bins, weights=w, minlength=10)
    mean = np.bincount(bins, weights=w * delta, minlength=10) / mass.clip(min=1e-15)
    between = mean[bins]
    within = delta - between
    between_gain = w @ (2 * residual * between - between**2)
    within_gain = w @ (2 * residual * within - within**2)
    np.testing.assert_allclose(w @ (between * within), 0, atol=1e-14)
    np.testing.assert_allclose(between_gain + within_gain, w @ gain, atol=1e-12)
    old = score(p, y, w)
    new = score(q, y, w)
    return dict(
        windows=len(frame),
        series=len(loo),
        reference=old["brier"],
        brier=new["brier"],
        **interval(frame, w, gain),
        loo_min=loo.min(),
        loo_max=loo.max(),
        loo_positive=(loo > 0).sum(),
        full_contribution=contribution,
        prior_ece=old["ece"],
        ece=new["ece"],
        prior_bias=w @ (p - y),
        bias=w @ (q - y),
        prior_bin_shift_gain=between_gain,
        within_bin_gain=within_gain,
        absolute_shift=w @ abs(delta),
        prior_auc=old["auc"],
        auc=new["auc"],
    )


def main():
    dev, _, _ = load_forecasts()
    d, h, _, _ = development()
    n = len(dev)
    np.testing.assert_array_equal(d.win.to_numpy()[:n], dev.win.to_numpy())
    post = h[:n, -1, 0, 13] > 0
    y = dev.win.to_numpy()
    w = weights(dev)
    rows = []
    for split in ("teams", "maps"):
        old = np.load(OUT / f"order-{split}-local.npz")
        z = np.load(OUT / f"fallcredit-{split}-local.npz")
        q = z["pred"]
        counts = np.load(OUT / f"readyorder-{split}-local.npz")["counts"]
        base = np.clip(old["base"] + ((counts - old["geometry"]) * old["values"]).sum(1), 0, 1)
        np.testing.assert_allclose(base, z["base"], atol=1e-12, rtol=0)
        np.testing.assert_allclose(np.clip(base + z["players"].sum(1), 0, 1), q, atol=1e-12, rtol=0)
        for key, p in (("counts", base), ("order", old["behavior"]), ("inc", old["inc"])):
            total = w * ((p - y) ** 2 - (q - y) ** 2)
            for phase, keep in (("all", np.ones(n, bool)), ("preplant", ~post), ("postplant", post)):
                record = audit(dev[keep], p[keep], q[keep], total[keep].sum())
                rows.append(dict(split=split, control=key, phase=phase, **record))
            np.testing.assert_allclose(
                rows[-1]["full_contribution"] + rows[-2]["full_contribution"], rows[-3]["gain"], atol=1e-12
            )
    table = pd.DataFrame(rows)
    assert np.isfinite(table.select_dtypes("number")).all().all()
    benchmark = pd.read_csv(OUT / "fallcheck.csv").set_index(["split", "control"]).sort_index()
    all_rows = table[table.phase == "all"].set_index(["split", "control"]).sort_index()
    for field in ("reference", "brier", "gain", "improved", "ece"):
        np.testing.assert_allclose(all_rows[field], benchmark[field], atol=1e-12, rtol=0)
    print(table[table.control == "counts"].round(7).to_string(index=False))
    table.to_csv(Path(__file__).with_name("development") / "fallrobust.csv", index=False)


if __name__ == "__main__":
    main()
