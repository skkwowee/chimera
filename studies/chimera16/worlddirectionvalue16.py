"""Directional opening aim and nested trade value. Development only."""

import numpy as np
import pandas as pd
from scipy.special import expit
from worldopentradeonset16 import OUT, degrees, joint, main
from worldpreaim16 import fit


def compare(d, past, now, k, age, stop, trade, lead, u, i, base, cues, swap, *, extension=None):
    n = len(d)
    assert n == 1749 and (lead >= 16).sum() == 210
    j = k[u]
    old = np.exp(-degrees(past) / 16)
    hist = np.c_[old[u, i, j], old[u, j, i]]
    state = np.c_[base, cues[:, 2:]]
    current = np.c_[state, cues[:, :2]]
    full = np.c_[current, hist]
    series = d.series.to_numpy()
    ids = np.unique(series, return_inverse=True)[1]
    counts = np.bincount(ids)
    sample = np.random.default_rng(16).integers(len(counts), size=(3000, len(counts)))
    win = d.win.to_numpy() == (k >= 5)
    np.testing.assert_array_equal(win[u], d.win.to_numpy()[u] == (i < 5))
    context = [np.ones(n), k >= 5, age / 6400]
    for side in (True, False):
        live = (now[:, :, 5] > 0) & ((np.arange(10) // 5 == k[:, None] // 5) == side)
        context.extend([(live * now[:, :, c]).sum(1) / scale for c, scale in [(5, 100), (6, 100), (7, 5000), (14, 3)]])
    pool = full[:, 1:].reshape(n, 4, -1)
    direct = np.c_[np.column_stack(context), pool.max(1), pool.mean(1)]
    rows = []

    def record(split, limit, task, name, loss, ref):
        diff = loss - ref
        sums = np.bincount(ids, weights=diff)
        lo, hi = np.quantile(sums[sample].sum(1) / counts[sample].sum(1), [0.025, 0.975])
        rows.append(
            dict(
                split=split,
                seconds=limit // 64,
                task=task,
                model=name,
                rounds=n,
                loss=loss.mean(),
                delta=diff.mean(),
                low=lo,
                high=hi,
            )
        )

    if extension is not None:
        return extension(d, k, stop, trade, u, i, full, direct, win, swap, record, rows)
    for split, fold in [("series", ids % 5), ("maps", np.unique(d["map"], return_inverse=True)[1])]:
        baseline = (fit(direct, win, fold, series) - win) ** 2
        for limit in (64, 320):
            y = np.where(stop <= limit, trade, 10)
            early = np.where(lead >= 16, y, 10)
            for name, z in dict(
                current=current,
                no_aim=state,
                responder=np.c_[state, cues[:, 0]],
                opener=np.c_[state, cues[:, 1]],
                history=full,
                wrong_history=np.c_[current, hist[swap]],
            ).items():
                p = joint(z, u, i, early, series, fold)
                loss = -np.log(p[np.arange(n), early])
                if name == "current":
                    ref = loss
                record(split, limit, "onset_nll", name, loss, ref)
            prob = 1 - joint(full, u, i, y, series, fold)[:, 10]
            stacked = np.full(n, np.nan)
            for f in np.unique(fold):
                test = fold == f
                train = ~np.isin(series, series[test])
                keep = train[u]
                g = (train.cumsum() - 1)[u[keep]]
                inner = joint(full[keep], g, i[keep], y[train], series[train], ids[train] % 3)
                feature = prob.copy()
                feature[train] = 1 - inner[:, 10]
                stacked[test] = fit(np.c_[direct, feature], win, fold, series, masks=[(train, test)])[test]
            assert np.isfinite(stacked).all()
            _, coef = fit(np.c_[direct, y < 10], win, fold, series, coefficients=True)
            logit = (coef[:, :-1] * direct).sum(1)
            integrated = (1 - prob) * expit(logit) + prob * expit(logit + coef[:, -1])
            for name, loss in dict(
                direct=baseline, stack=(stacked - win) ** 2, integrate=(integrated - win) ** 2
            ).items():
                record(split, limit, "win_brier", name, loss, baseline)
    pd.DataFrame(rows).to_csv(OUT / "worlddirectionvalue16_scores.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main(extension=compare)
