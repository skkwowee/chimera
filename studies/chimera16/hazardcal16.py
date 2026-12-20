"""Calibration audit for frozen 20s preplant development forecasts.

Series-round weights are recomputed within each clock slice. Slopes and
intercepts are diagnostic weighted logistic regressions on forecast logits,
never applied to probabilities. ECE uses ten fixed equal-width bins.
"""

import numpy as np
import pandas as pd
from defuseaudit16 import round_limits
from history16 import OUT, load_forecasts
from order16 import weights
from scipy.optimize import root
from scipy.special import expit, logit


def calibration(p, y, w):
    bins = np.minimum((10 * p).astype(int), 9)
    ece = np.abs(np.bincount(bins, weights=w * (p - y), minlength=10)).sum()
    x = np.column_stack([np.ones(len(p)), logit(np.clip(p, 1e-8, 1 - 1e-8))])
    intercept = slope = np.nan
    if np.ptp(x[:, 1]) > 1e-8 and y.any() and not y.all():
        fit = root(lambda b: x.T @ (w * (expit(x @ b) - y)), [0.0, 1.0])
        if np.max(np.abs(fit.fun)) < 1e-8:
            intercept, slope = fit.x
    return dict(
        rate=w @ y, mean=w @ p, bias=w @ (p - y), ece=ece, intercept=intercept, slope=slope, brier=w @ ((p - y) ** 2)
    )


def audit(split, cache):
    dev = load_forecasts()[0]
    ix = np.flatnonzero(np.load(OUT / "forkpath-local.npz")["source"][: len(dev)] > 0)
    d = dev.iloc[ix].reset_index(drop=True)
    plant = np.load(OUT / "plantregion-local.npz")["delay"][ix] <= 20
    end = (round_limits(d) <= 1280) & ~plant
    deadline = d.seconds.to_numpy() + 20 >= 115
    assert len(ix) == 5831 and plant.sum() == 919 and end.sum() == 747
    assert (plant | end)[deadline].all()
    rows = []
    for name, data in cache.items():
        p = data.astype(float)
        assert p.shape == (len(ix), 3) and np.isfinite(p).all() and p.min() >= -1e-7 and p.max() <= 1 + 1e-7
        np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
        p = p.clip(0, 1)
        for scope, a in dict(all=ix >= 0, early=~deadline, deadline=deadline).items():
            frame = d.loc[a]
            for mode, w in dict(series_round=weights(frame), window=np.ones(len(frame)) / len(frame)).items():
                for j, (target, y) in enumerate([("plant", plant), ("end", end)], 1):
                    rows.append(
                        dict(
                            split=split,
                            model=name,
                            scope=scope,
                            weight=mode,
                            target=target,
                            windows=a.sum(),
                            events=y[a].sum(),
                            rounds=len(frame.drop_duplicates(["series", "demo", "round"])),
                            **calibration(p[a, j], y[a], w),
                        )
                    )
    return rows


def main():
    rows = []
    for split in ("teams", "maps"):
        with np.load(OUT / f"planthazard-{split}-local.npz") as cache:
            rows.extend(audit(split, cache))
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "hazardcal.csv", index=False)
    print(table.query("weight=='series_round' and scope=='all'").round(5).to_string(index=False))


if __name__ == "__main__":
    main()
