"""Frozen first-damage probability shifts vs incumbent T-win residuals.
Shift = change in (T minus CT) first-damage scores. Equal series then
equal round within each phase. Center within series before decomposing
covariance into top absolute shifts and rest, retaining phase weights.
Series bootstrap holds ranks fixed. Descriptive only, no recalibration.
"""

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts
from order16 import weights


def audit(frame, x, residual):
    w = weights(frame)
    ids = pd.factorize(frame.series)[0]
    k = ids.max() + 1
    assert k == 16

    def avg(z):
        return np.bincount(ids, weights=w * z) * k

    xc = x - avg(x)[ids]
    yc = residual - avg(residual)[ids]
    prod = xc * yc
    corr = w @ prod / np.sqrt((w @ xc**2) * (w @ yc**2))
    order = np.argsort(-abs(x), kind="stable")
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    top = rank < int(np.ceil(0.10 * len(rank)))
    draws = np.random.default_rng(16).integers(k, size=(10000, k))
    rows = []
    for scope, a in dict(all=rank >= 0, top1pct=rank < np.ceil(0.01 * len(rank)), top10pct=top, rest=~top).items():
        mass = w[a].sum()
        by = avg(prod * a)
        lower, upper = np.quantile(by[draws].mean(1), [0.025, 0.975])
        omit = (by.sum() - by) / (k - 1)
        part = frame.loc[a]
        row = dict(
            scope=scope,
            windows=a.sum(),
            rounds=len(part.drop_duplicates(["series", "demo", "round"])),
            series=part.series.nunique(),
            positive_series=(by > 0).sum(),
            mass=mass,
            mean_abs=np.average(abs(x[a]), weights=w[a]),
            min_abs=abs(x[a]).min(),
            shift_energy=(w[a] @ xc[a] ** 2) / (w @ xc**2),
            abs_product_share=(w[a] @ abs(prod[a])) / (w @ abs(prod)),
            contribution=by.mean(),
            lower=lower,
            upper=upper,
            omit_min=omit.min(),
            omit_max=omit.max(),
            phase_corr=corr if scope == "all" else np.nan,
        )
        for side, m in dict(t=x > 0, ct=x < 0).items():
            z = m & a
            row[side + "_windows"] = z.sum()
            row[side + "_residual"] = np.average(residual[z], weights=w[z]) if z.any() else np.nan
        rows.append(row)
    np.testing.assert_allclose(rows[0]["contribution"], rows[2]["contribution"] + rows[3]["contribution"], atol=1e-12)
    return rows


def main():
    dev = load_forecasts()[0]
    n = len(dev)
    x = np.load(OUT.parent / "chimera12/history.npy", mmap_mode="r")[:n, -1]
    live = (x[:, :, 5] > 0).reshape(n, 2, 5).sum(2)
    quiet = ~np.load(OUT / "fireclock-local.npz")["counts"][:n, -1].any(1)
    r = np.flatnonzero(quiet & (live >= 2).all(1))
    assert len(r) == 8854
    post = x[r, 0, 13] > 0
    rows = []
    for split in ("teams", "maps"):
        cache = np.load(OUT / f"gaprace-{split}-local.npz")
        np.testing.assert_array_equal(r, cache["r"])
        residual = dev.win.to_numpy()[r] - np.load(OUT / f"territorymix-{split}-local.npz")["incumbent"][r]
        for model, control in [
            ("forward", "state"),
            ("reverse", "state"),
            ("forward", "reverse"),
            ("forward_gap", "forward"),
        ]:
            diff = cache[model] - cache[control]
            shift = diff[:, 0] - diff[:, 1]
            for phase, a in dict(all=r >= 0, pre=~post, post=post).items():
                for record in audit(dev.iloc[r[a]], shift[a], residual[a]):
                    rows.append(dict(split=split, model=model, control=control, phase=phase, **record))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gapresid.csv", index=False)
    print(
        out.query("scope=='all' or (model=='forward' and control=='state' and phase=='all')")[
            [
                "split",
                "model",
                "control",
                "phase",
                "scope",
                "positive_series",
                "contribution",
                "lower",
                "upper",
                "phase_corr",
                "shift_energy",
            ]
        ]
        .round(7)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
