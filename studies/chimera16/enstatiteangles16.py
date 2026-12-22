"""Enstatite. Audit simultaneous pressure from separated angles.

Single and Cross use one or several opponents ready within eight
ticks with a clear probe inside 45 degrees and no recorded flash.
Wide requires at least one such pair at least 30 degrees apart
from the recipient's current 3D origin. Tight is the other Cross
subset. Compare empirical rates and residuals after conditioning
on held estimates. Associations only. Intervals resample whole
series, preserving group sizes within a resampled series. Discard
empty resamples. Use the affected player's team for round wins.
"""

import numpy as np
import pandas as pd
from enstatitefan16 import FILE
from enstatiteprice16 import FILE_OUT, mark
from enstatitescore16 import FILE as SIMPLE
from enstatitescore16 import OUT, PRIOR, assess, conditions, development, exchange, models, read, terms


def gap(rows, z, m, fr, mask, actual, pred):
    series = pd.factorize(fr.series, sort=True)[0]
    size = series.max() + 1
    boot = np.random.default_rng(1618).multinomial(size, np.ones(size) / size, 6000)
    for tag, other in (("wide", "tight"), ("wide", "single"), ("cross", "single")):
        for scope in ("all", "first"):
            tab = []
            for name in (tag, other):
                i, j = np.where(mask[name])
                if scope == "first":
                    first = np.unique(z["r"][m][i], return_index=True)[1]
                    i, j = i[first], j[first]
                u = [np.ones(len(i))]
                for k in actual:
                    u.extend([actual[k][i, j], pred[k][i, j]])
                sum_ = np.zeros((size, len(u)))
                np.add.at(sum_, series[i], np.stack(u, 1))
                tab.append(sum_)
            a, b = tab
            aa, bb = boot @ a, boot @ b
            ok = (aa[:, 0] > 0) & (bb[:, 0] > 0)
            diff = aa[ok, 1:] / aa[ok, :1] - bb[ok, 1:] / bb[ok, :1]
            assert ok.mean() > 0.99
            for k, key in enumerate(actual):
                obs = diff[:, 2 * k]
                residual = obs - diff[:, 2 * k + 1]
                l, h = np.quantile(obs, [0.025, 0.975])
                rl, rh = np.quantile(residual, [0.025, 0.975])
                x = a.sum(0)
                y = b.sum(0)
                left = x[2 * k + 1] / x[0]
                right = y[2 * k + 1] / y[0]
                rate = x[2 * k + 2] / x[0] - y[2 * k + 2] / y[0]
                rows.append(
                    dict(
                        split="strict",
                        scope=scope,
                        task=key,
                        n=int(x[0]),
                        model=tag,
                        ref=other,
                        comparison=int(y[0]),
                        positive=x[2 * k + 1],
                        ref_positive=y[2 * k + 1],
                        observed=left,
                        ref_rate=right,
                        series_n=int((a[:, 0] > 0).sum()),
                        difference=left - right,
                        forecast_gap=rate,
                        low=l,
                        high=h,
                        residual=left - right - rate,
                        residual_low=rl,
                        residual_high=rh,
                    )
                )


def main():
    z = read()
    m = z["dt"] == 16
    fr = development()[0].iloc[z["r"][m]].reset_index(drop=True)
    mask = conditions(z, m)
    mask["tight"] = mask["cross"] & ~mask["wide"]
    outcome = terms(exchange(z)[0][m])
    rows = []
    for s in ("strict", "teams", "maps"):
        raw = models(FILE, z, m, s)
        pred = {k: terms(q) for k, q in raw.items()}
        q = models(SIMPLE, z, m, s)["flat"].astype(float)
        prior = models(PRIOR, z, m, s)["split"].astype(float)
        pred["flat"] = terms(q)
        assess(rows, z, m, fr, s, {k: mask[k] for k in ("live", "cross", "single")}, outcome, pred, "fan")
        if s != "strict":
            continue
        with np.load(FILE_OUT) as f:
            for k in ("r", "tick", "killer", "dt"):
                np.testing.assert_array_equal(f[k], z[k][m])
            w = f[s + "_prior"]

        def perspective(v):
            return np.where(np.arange(10) < 5, 1 - v[:, None], v[:, None])

        actual = {k: outcome[k] for k in ("death", "empty", "other", "same", "hit")}
        actual["win"] = perspective(z["win"][m].astype(float))
        death = prior[:, :, 10:20].sum(2)
        p = {k: pred["flat"][k] for k in actual if k != "win"}
        p.update(death=death, empty=mark(prior, q).sum(2), win=perspective(w))
        gap(rows, z, m, fr, mask, actual, p)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "enstatiteangles.csv", index=False, float_format="%.9f")
    print(
        df[(df.model == "wide") & (df.ref == "tight") & (df.scope == "all")][
            ["task", "difference", "low", "high", "residual"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
