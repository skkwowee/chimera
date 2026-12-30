"""Competing preplant deaths at the first kill. Development spectator only."""

from functools import partial

import numpy as np
import pandas as pd
from scipy.special import expit
from worlddirectionvalue16 import OUT, compare, fit, joint, main


def labels(d, k, stop, trade, u, i):
    with np.load(OUT / "popfire-local.npz") as z:
        events = z["events"]
    target = np.full(len(d), 20)
    other = np.zeros(len(d), bool)
    live = np.zeros((len(d), 10), bool)
    live[u, i] = True
    for h, (row, t, plant) in enumerate(zip(d.trigger_row, d.trigger_tick, d.trigger_plant, strict=True)):
        end = t + stop[h]
        if stop[h] > 320 or end >= plant:
            continue
        lo, hi = np.searchsorted(events[:, 0], [row, row + 1])
        _, tick, a, b, gun, kind, _ = events[lo:hi].T
        e = np.flatnonzero((tick == end) & (kind == 1))
        if not len(e):
            continue
        other[h] = True
        if len(e) != 1 or not gun[e[0]]:
            continue
        s, v = a[e[0]], b[e[0]]
        if 0 <= s < 10 and live[h, s] and v == k[h]:
            target[h] = s
        elif s == k[h] and 0 <= v < 10 and live[h, v]:
            target[h] = 10 + v
        other[h] = target[h] == 20
    np.testing.assert_array_equal(np.minimum(target, 10), trade)
    return target, other


def experiment(d, k, stop, trade, u, i, full, direct, win, swap, record, rows):
    target, other = labels(d, k, stop, trade, u, i)
    n = len(d)
    series = d.series.to_numpy()
    ids = np.unique(series, return_inverse=True)[1]
    wrong = full.copy()
    wrong[:, 6:] = full[swap, 6:]
    for split, fold in [("series", ids % 5), ("maps", np.unique(d["map"], return_inverse=True)[1])]:
        baseline = (fit(direct, win, fold, series) - win) ** 2
        masks = [(~np.isin(series, series[fold == f]), fold == f) for f in np.unique(fold)]
        for limit in (64, 320):
            y = np.where(stop <= limit, target, 20)
            obs = np.where(y < 10, 0, np.where(y < 20, 1, np.where(other & (stop <= limit), 2, 3)))
            assert (obs == 0).sum() == (134 if limit == 64 else 319)
            print(split, limit, np.bincount(obs))
            prior = np.zeros((n, 4))
            for train, test in masks:
                prior[test] = np.bincount(obs[train], minlength=4) / train.sum()
            residual = fit(direct, obs == 2, fold, series, masks=[(train & (y == 20), test) for train, test in masks])
            ref = -np.log(prior[np.arange(n), obs])
            for name, z in dict(own=full, swap=wrong).items():
                p = joint(z, u, i, y, series, fold, competing=True)
                weights = np.c_[p[:, :10].sum(1), p[:, 10:20].sum(1), p[:, 20] * residual, p[:, 20] * (1 - residual)]
                np.testing.assert_allclose(weights.sum(1), 1)
                record(split, limit, "event_nll", name, -np.log(weights[np.arange(n), obs]), ref)
                event_loss = -np.log(weights[np.arange(n), obs])
                if name == "own":
                    own_loss = event_loss
                else:
                    record(split, limit, "vs_swap", "own", own_loss, event_loss)
                for width in (1, 2, 3):
                    _, coef = fit(np.c_[direct, np.eye(4)[obs, :width]], win, fold, series, coefficients=True)
                    logit = (coef[:, :-width] * direct).sum(1)
                    branches = expit(logit[:, None] + np.c_[coef[:, -width:], np.zeros(n)])
                    prob = np.c_[weights[:, :width], weights[:, width:].sum(1)]
                    pred = (prob * branches).sum(1)
                    loss = (pred - win) ** 2
                    record(split, limit, "win_brier", f"{name}_{width + 1}", loss, baseline)
                    if name == "own":
                        if width == 1:
                            binary = loss
                        elif width == 3:
                            record(split, limit, "vs_binary", "own_4", loss, binary)
    pd.DataFrame(rows).to_csv(OUT / "worldopeningbranches16_scores.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main(extension=partial(compare, extension=experiment))
