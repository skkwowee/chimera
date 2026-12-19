"""Audit cached held-out half-second action forecasts. No new fitting.

Pair correlations compare the same focal players with both ranked partners
eligible for the task. Same-window errors are descriptive only. Lag contrasts
compare focal residuals where just the nearest or just the second had the
prior action. Prior brakes use the same motion thresholds a frame earlier.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from order16 import weights


def corr(a, b, w):
    x = a - w @ a
    y = b - w @ b
    return w @ (x * y) / np.sqrt((w @ (x * x)) * (w @ (y * y)))


def main():
    d = load_forecasts()[0]
    n = len(d)
    h = development()[1][:n]
    x = h[:, -2]
    live = x[:, :, 5] > 0
    side = np.arange(10) // 5
    same = side[:, None] == side
    ally = live[:, None, :] & same & ~np.eye(10, dtype=bool)
    dist = np.linalg.norm(x[:, :, None, :3] - x[:, None, :, :3], axis=3)
    order = np.argsort(np.where(ally, dist, np.inf), axis=2)
    fire = np.load(OUT / "fireclock-local.npz")["counts"][:n] > 0
    cue = (~same & fire[:, 2, None, :]).any(2)
    old, pace, end = np.linalg.norm(np.diff(h[:, -4:, :, :2], axis=1), axis=3).transpose(1, 0, 2)
    check = pd.read_csv(OUT / "partnerpolicy.csv")
    rows = []
    for task, eligible, label, prior in [
        ("fire", ~fire[:, 2], fire[:, 3], fire[:, 2]),
        ("brake", (pace >= 60) & (h[:, -1, :, 5] > 0), end < 30, (old >= 60) & (pace < 30)),
    ]:
        r, i = np.where(live & (ally.sum(2) >= 2) & eligible)
        j, k = order[r, i, :2].T
        pos = np.full((n, 10), -1, int)
        pos[r, i] = np.arange(len(r))
        a, b = pos[r, j], pos[r, k]
        y = label[r, i].astype(float)
        for split in ("teams", "maps"):
            cache = np.load(OUT / f"partnerpolicy-{task}-{split}-local.npz")
            np.testing.assert_array_equal(cache["r"], r)
            np.testing.assert_array_equal(cache["i"], i)
            for scope, q in [("all", r >= 0), ("fire", cue[r, i]), ("quiet", ~cue[r, i])]:
                w = weights(d.iloc[r[q]].reset_index(drop=True))
                paired = q & (a >= 0) & (b >= 0)
                wp = weights(d.iloc[r[paired]].reset_index(drop=True))
                u = q & prior[r, j] & ~prior[r, k]
                v = q & prior[r, k] & ~prior[r, j]
                wu = weights(d.iloc[r[u]].reset_index(drop=True))
                wv = weights(d.iloc[r[v]].reset_index(drop=True))
                for model in ("team", "nearest", "second"):
                    p = cache[model]
                    err = y - p
                    bins = np.minimum((p[q] * 10).astype(int), 9)
                    ece = abs(np.bincount(bins, weights=w * err[q])).sum()
                    brier = w @ (err[q] ** 2)
                    if model == "team":
                        sub = check[
                            (check.task == task)
                            & (check.split == split)
                            & (check.scope == scope)
                            & (check.model == model)
                        ]
                        np.testing.assert_allclose([w @ y[q], brier], sub[["rate", "brier"]].iloc[0], atol=1e-10)
                    near = corr(err[paired], err[a[paired]], wp)
                    second = corr(err[paired], err[b[paired]], wp)
                    ss = pd.factorize(d.series)[0][r]
                    group = np.bincount(ss[u], weights=wu * err[u], minlength=16) - np.bincount(
                        ss[v], weights=wv * err[v], minlength=16
                    )
                    assert len(np.unique(ss[u])) == len(np.unique(ss[v])) == 16
                    lo, hi = np.quantile(
                        np.random.default_rng(16).choice(group, size=(3000, 16)).sum(1), [0.025, 0.975]
                    )
                    rows.append(
                        dict(
                            task=task,
                            split=split,
                            scope=scope,
                            model=model,
                            players=q.sum(),
                            rate=w @ y[q],
                            forecast=w @ p[q],
                            gap=w @ err[q],
                            ece=ece,
                            brier=brier,
                            pairs=paired.sum(),
                            near_corr=near,
                            second_corr=second,
                            difference=near - second,
                            prior_near=u.sum(),
                            prior_second=v.sum(),
                            near_gap=wu @ err[u],
                            second_gap=wv @ err[v],
                            prior_diff=wu @ err[u] - wv @ err[v],
                            lower=lo,
                            upper=hi,
                            positive=(group > 0).sum(),
                        )
                    )
    pd.DataFrame(rows).to_csv(OUT / "partnercal.csv", index=False)


if __name__ == "__main__":
    main()
