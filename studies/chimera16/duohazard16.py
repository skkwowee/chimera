"""Forecast two distinct shooters on one quiet side before the action starts.
Competing early fire, at least one shot if still quiet, then a second shooter.
Every test row uses predicted probabilities for all three stages.
"""

import numpy as np
import pandas as pd
from duocall16 import data, fit
from duonoise16 import data as cues
from history16 import OUT, development, folds, load_forecasts
from sklearn.ensemble import HistGradientBoostingClassifier


def build(d, h):
    u, r, i, j, a, b, personal, pair, joint, t = data(h)
    key = r * 2 + i // 5
    g, start = np.unique(key, return_index=True)
    assert np.all(np.diff(key) >= 0)
    side = g % 2
    row = g // 2
    ids = np.arange(5) + 5 * side[:, None]
    live = h[row[:, None], -1, ids, 5] > 0
    count = live.sum(1)
    assert np.array_equal(count * (count - 1) // 2, np.diff(np.r_[start, len(key)]))
    times = np.load(OUT / "nextfire-local.npy")[row[:, None], ids]
    first, second = np.sort(np.where(times > 0, times, 999), axis=1)[:, :2].T
    base = np.c_[side, d.seconds.to_numpy()[row] / 100, count / 5, personal[a[start], 1], personal[a[start], 5]]

    def maximum(x):
        return np.maximum.reduceat(x, start, axis=0)

    peak = maximum(np.maximum(personal[a], personal[b]))
    runner = maximum(np.minimum(personal[a], personal[b]))
    state = np.c_[base, peak[:, 2:], runner[:, 2:], maximum(pair[:, -1])]
    full = np.c_[state, maximum(joint[:, -6:])]
    return row, side, base, state, full, first, second


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    r, side, base, state, x, first, second = build(d, h)
    quiet = first >= 32
    anyshot = first <= 192
    two = second <= 192
    y = quiet & two
    ok = r < n
    rows, label, early, now, prior, _ = cues(d, h)
    assert np.array_equal(r, rows) and np.array_equal(y, label) and np.array_equal(~quiet, early)
    steps = np.c_[state, prior[:, 4], now[:, 4]]
    reach = np.c_[steps, prior[:, 2:4], now[:, 2:4]]
    assert ok.sum() == 20319 and y[ok].sum() == 858
    series = d.series.to_numpy()[r]
    records = []
    for split in ("teams", "maps"):
        pred = {
            k: np.full(len(y), np.nan)
            for k in ("clock", "direct", "gate", "stages", "personal", "trees", "steps", "reach")
        }
        for _, _, tr, te in folds(d, split == "maps"):
            train, test = np.isin(r, tr), np.isin(r, te)
            if not test.any():
                continue
            assert not set(series[train]) & set(series[test])
            pred["clock"][test] = fit(base, y, train, test)
            pred["direct"][test] = fit(x, y, train, test)
            for name, f in [("stages", x), ("personal", state), ("steps", steps), ("reach", reach)]:
                q = fit(f, quiet, train, test)
                one = fit(f, anyshot, train & quiet, test)
                follow = fit(f, two, train & quiet & anyshot, test)
                pred[name][test] = q * one * follow
                if name == "stages":
                    pred["gate"][test] = q * fit(f, two, train & quiet, test)
            m = HistGradientBoostingClassifier(
                max_iter=55,
                max_leaf_nodes=9,
                min_samples_leaf=90,
                l2_regularization=3,
                early_stopping=False,
                random_state=16,
            )
            pred["trees"][test] = m.fit(x[train], y[train]).predict_proba(x[test])[:, 1]
        for name, p in pred.items():
            assert np.array_equal(np.isfinite(p), ok)
            idx = np.flatnonzero(ok)
            best = idx[np.argsort(-p[idx], kind="stable")[:400]]
            for scope, ix in [("all", idx), ("best400", best), ("p20", idx[p[idx] >= 0.2])]:
                if not len(ix):
                    continue
                good = ix[y[ix]]
                delta = (pred["direct"][ix] - y[ix]) ** 2 - (p[ix] - y[ix]) ** 2
                by = pd.Series(delta).groupby(series[ix]).agg(["sum", "size"])
                sums = by.to_numpy()[np.random.default_rng(16).integers(len(by), size=(4000, len(by)))].sum(1)
                lo, hi = np.quantile(sums[:, 0] / sums[:, 1], [0.025, 0.975])
                records.append(
                    dict(
                        split=split,
                        model=name,
                        scope=scope,
                        calls=len(ix),
                        hits=len(good),
                        false_calls=len(ix) - len(good),
                        early=(~quiet[ix]).sum(),
                        forecast=p[ix].mean(),
                        rate=y[ix].mean(),
                        lead=np.median(first[good]) / 64 if len(good) else np.nan,
                        brier=np.mean((p[ix] - y[ix]) ** 2),
                        gain=delta.mean(),
                        lower=lo,
                        upper=hi,
                    )
                )
        np.savez(OUT / f"duohazard-{split}-local.npz", r=r[ok], side=side[ok], **{k: v[ok] for k, v in pred.items()})
    out = pd.DataFrame(records)
    out.to_csv(OUT / "duohazard.csv", index=False)
    print(out.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
