"""Balsa. Test the fixed stock logistic control at the earlier injury pause.

Primary: strict paired winner Brier for Stock versus Edge at First5,
the earliest eligible Balsabank update with 5v5 alive per round. Model
the probability that the wounded player's side wins. All folds, inputs
and scopes match the existing Balsa study. Stock extends the count cells
of Balsavalue to 5v1 through 5v5. The common roster channel here reports
index injury amount rather than elapsed death time. Use the same scaling
and C=.05. Neither held forecasts nor held wins enter fitting. Half is
the fixed arithmetic mean of Stock and Edge. No search over their prices.

Also pair Stock with Teak Chain at the earlier study's separate landmark
after the second update of a teammate death. Score the fallen side's
chance of winning. These populations and targets must not be pooled.
All scores are development diagnostics. Strict excludes event, both teams
and map. Map-only folds can share series across maps. Intervals resample
series at fixed fitted probabilities. Positive gain reduces Brier.
"""

import numpy as np
import pandas as pd
from aldernet16 import SPLITS, folds
from balsabank16 import BANK
from balsascore16 import scopes
from balsavalue16 import design, fit, inputs
from cedarview16 import first
from history16 import OUT, development
from rotateroute16 import bootstrap
from teakbank16 import BANK as TEAK


def controls(t):
    n = len(t["r"])
    a, b = t["live"].reshape(n, 2, 5).sum(2).T
    assert ((a >= 1) & (b >= 1) & (a <= 5) & (b <= 5)).all()
    np.testing.assert_array_equal(t["roster"][:, [6, 9]], np.c_[a, b])
    team = t["resource"]
    sec = t["roster"][:, 1]
    bomb = t["roster"][:, 5]
    side = t["side"].astype(float)
    return np.c_[
        t["roster"],
        team.reshape(n, -1),
        sec * side,
        bomb * side,
        np.eye(25)[(a - 1) * 5 + b - 1],
        (a - b) / (a + b),
        (team[:, 0, 0] - team[:, 1, 0]) / (a + b),
        team[:, 0, 2] / a,
        team[:, 1, 2] / b,
        side * (a - b),
        bomb * (a - b),
        sec * (a - b),
    ]


def evaluate(t, d, rows, kind):
    r = t["r"]
    y = t["won"]
    np.testing.assert_array_equal(y, (d.win.to_numpy()[r] > 0) == t["side"])
    if kind == "balsa":
        x = controls(t)
        np.testing.assert_array_equal(t["full"], t["live"].all(1))
        scope = scopes(t)
        key = "edge"
    else:
        k, v, _, balanced = inputs(t)
        x = v[:, :k]
        np.testing.assert_array_equal(x, np.delete(controls(t), np.s_[52:57], axis=1))
        scope = dict(
            all=np.arange(len(r)), first=first(r, t["clock"], -np.arange(len(r))), balanced=np.flatnonzero(balanced)
        )
        key = "chain"
    for s in SPLITS:
        tr, te = folds(d, r, s)
        p = np.full(len(r), np.nan)
        for a, b in zip(tr, te, strict=True):
            assert not np.intersect1d(r[a], r[b]).size
            u = design(x, a)
            p[b] = fit(u[a], y[a]).predict_proba(u[b])[:, 1]
        assert np.isfinite(p).all()
        bank = dict(stock=p)
        for name in (key, "roster"):
            with np.load(OUT / f"{kind}net-{s}-{name}-local.npz") as f:
                np.testing.assert_array_equal(f["e"], t["e"])
                bank[name] = f["pred"][:, 0].astype(float)
        tests = [(key, "stock"), ("roster", "stock"), ("roster", key)]
        if kind == "balsa":
            bank["half"] = (bank[key] + p) * 0.5
            tests.extend([(key, "half"), ("stock", "half")])
        for label, ix in scope.items():
            paired = bootstrap(d, r[ix])
            actual = y[ix]
            truth = actual.mean()
            for ref, model in tests:
                before = bank[ref][ix]
                after = bank[model][ix]
                base = (before - actual) ** 2
                trial = (after - actual) ** 2
                rows.append(
                    dict(
                        bank=kind,
                        split=s,
                        scope=label,
                        ref=ref,
                        model=model,
                        n=len(ix),
                        rounds=len(np.unique(r[ix])),
                        base=base.mean(),
                        score=trial.mean(),
                        **paired(base - trial),
                        rate=truth,
                        mean_ref=before.mean(),
                        mean=after.mean(),
                        ece_ref=ece(before, actual),
                        ece=ece(after, actual),
                    )
                )


def ece(p, y):
    bins = np.minimum((10 * p).astype(int), 9)
    return abs(np.bincount(bins, weights=p - y)).sum() / len(y)


def main():
    rows = []
    d = development()[0]
    for path, name in ((BANK, "balsa"), (TEAK, "teak")):
        with np.load(path) as f:
            t = (
                {
                    k: f[k]
                    for k in ("e", "r", "clock", "won", "roster", "resource", "live", "side", "full", "victim")
                    if k in f
                }
                if name == "balsa"
                else dict(f)
            )
        evaluate(t, d, rows, name)
    pd.DataFrame(rows).to_csv(OUT / "balsastock.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
