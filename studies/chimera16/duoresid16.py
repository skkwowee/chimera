"""Audit frozen delayed shooting probabilities against development T-win residuals.
Use both-quiet windows, at least two live per side, independent of future labels.
Recompute equal series, equal round, equal window within round weights by phase.
Positive sign means larger T-minus-CT probability tracks better T results than
incumbent forecast. Diagnostic only. Bootstrap resamples whole series.
"""

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts
from order16 import weights


def summarize(frame, x, p, y):
    w = weights(frame)
    residual = y - p
    series = pd.factorize(frame.series)[0]
    k = series.max() + 1

    def avg(v):
        return np.bincount(series, weights=w * v) * k

    xx = x - avg(x)[series]
    yy = residual - avg(residual)[series]
    cov = avg(xx * yy)
    corr = cov.mean() / np.sqrt((w @ xx**2) * (w @ yy**2))
    draws = np.random.default_rng(16).integers(k, size=(20000, k))
    lo, hi = np.quantile(cov[draws].mean(1), [0.025, 0.975])
    omit = (cov.sum() - cov) / (k - 1)
    out = dict(
        windows=len(frame),
        rounds=len(frame.drop_duplicates(["series", "demo", "round"])),
        series=k,
        positive_series=(cov > 0).sum(),
        mean_gap=w @ x,
        t_win=w @ y,
        forecast=w @ p,
        residual=w @ residual,
        raw_product=w @ (x * residual),
        within_cov=cov.mean(),
        within_corr=corr,
        lower=lo,
        upper=hi,
        omit_min=omit.min(),
        omit_max=omit.max(),
    )
    for name, g in dict(t=x > 0, ct=x < 0).items():
        out[name + "_windows"] = g.sum()
        out[name + "_residual"] = np.average(residual[g], weights=w[g]) if g.any() else np.nan
    return out


def main():
    dev = load_forecasts()[0]
    n = len(dev)
    h = np.load(OUT.parent / "chimera12/history.npy", mmap_mode="r")[:n, -1]
    live = (h[:, :, 5] > 0).reshape(n, 2, 5).sum(2)
    quiet = ~np.load(OUT / "fireclock-local.npz")["counts"][:n, -1].reshape(n, 2, 5).any(2)
    eligible = quiet & (live >= 2)
    both = eligible.all(1)
    post = h[:, 0, 13] > 0
    rows = []
    for split in ("teams", "maps"):
        cache = np.load(OUT / f"duohazard-{split}-local.npz")
        r, s = cache["r"], cache["side"]
        np.testing.assert_array_equal([r, s], np.where(eligible))
        base = np.load(OUT / f"territorymix-{split}-local.npz")["incumbent"]
        y = dev.win.to_numpy()
        gaps = {}
        for name in ("steps", "personal", "clock"):
            probs = np.full((n, 2), np.nan)
            probs[r, s] = cache[name]
            gaps[name] = probs[:, 0] - probs[:, 1]
            np.testing.assert_array_equal(np.isfinite(gaps[name]), both)
        gaps["steps_minus_personal"] = gaps["steps"] - gaps["personal"]
        for phase, mask in dict(all=both, pre=both & ~post, post=both & post).items():
            for name, gap in gaps.items():
                row = summarize(dev.loc[mask], gap[mask], base[mask], y[mask])
                rows.append(dict(split=split, phase=phase, model=name, **row))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "duoresid.csv", index=False)
    print(
        out.query("model in ['steps','steps_minus_personal']")[
            [
                "split",
                "phase",
                "model",
                "windows",
                "series",
                "positive_series",
                "within_cov",
                "within_corr",
                "lower",
                "upper",
                "t_residual",
                "ct_residual",
            ]
        ]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
