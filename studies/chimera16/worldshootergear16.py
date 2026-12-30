"""Disentangle active equipment proxies and test opener round value. Development only."""

from functools import partial

import numpy as np
import pandas as pd
from worldlinehit16 import OUT, compare, fit, main
from worldteamtrade16 import joint


def evaluate(d, k, r, src, dst, first, open_line, x, *, now, age):
    n = len(d)
    groups, g = np.unique(10 * r + src, return_inverse=True)
    rid = groups // 10
    s = groups % 10
    assert len(groups) == 9 * n
    t = np.full(len(groups), 99)
    np.minimum.at(t, g, first)
    earliest = (first == t[g]) & (first < 99)
    unique = earliest & (np.bincount(g[earliest], minlength=len(groups))[g] == 1)
    y = np.full(len(groups), 10)
    y[g[unique]] = dst[unique]
    assert (y < 10).sum() == 789
    gear = now[rid, s, 8:11]
    ammo, reload, scope = gear.T
    values = np.c_[ammo.clip(0, 30) / 30, ammo <= 0, reload, scope]
    print("nonpositive, reload, scope", values[:, 1:].sum(0))
    own = s // 5 == k[rid] // 5
    win = d.win.to_numpy() == (k >= 5)
    context = [np.ones(n), k >= 5, age / 6400]

    def pool(v):
        return np.column_stack(
            [np.bincount(rid, weights=col * mask, minlength=n) for mask in (own, ~own) for col in v.T]
        )

    economy = pool(now[rid, s][:, [5, 6, 7, 14]] / np.array([100, 100, 5000, 3]))
    threat = np.zeros((len(groups), 4))
    np.maximum.at(threat, g, np.c_[x[:, 3:5], x[:, 6] * (1 - x[:, 7]), x[:, 4] * x[:, 6] * (1 - x[:, 7])])
    compact = np.c_[np.column_stack(context), economy, pool(threat)]
    peer = np.arange(len(groups))
    for mask in (own, ~own):
        idx = np.flatnonzero(mask).reshape(n, -1)
        peer[idx] = np.roll(idx, 1, axis=1)
    np.testing.assert_allclose(pool(values), pool(values[peer]), atol=1e-6)
    assert (peer != np.arange(len(groups))).all() and (rid[peer] == rid).all()

    def align(v):
        return pool(v * threat[:, 3, None])

    series = d.series.to_numpy()
    ids = np.unique(series, return_inverse=True)[1]
    counts = np.bincount(ids)
    sample = np.random.default_rng(16).integers(len(counts), size=(3000, len(counts)))
    rows = []

    def score(split, task, name, loss, ref):
        diff = loss - ref
        sums = np.bincount(ids, weights=diff)
        lo, hi = np.quantile(sums[sample].sum(1) / counts[sample].sum(1), [0.025, 0.975])
        rows.append(
            dict(split=split, task=task, model=name, rounds=n, loss=loss.mean(), delta=diff.mean(), low=lo, high=hi)
        )

    blocks = dict(
        base=values[:, :0],
        ammo=values[:, :2],
        nonpositive=values[:, 1:2],
        amount=values[:, :1],
        reload=values[:, 2:3],
        scope=values[:, 3:],
        full=values,
        peer=values[peer],
    )
    for split, fold in [("series", ids % 5), ("maps", np.unique(d["map"], return_inverse=True)[1])]:
        for name, v in blocks.items():
            p = joint(np.c_[x, v[g]], g, dst, y, series[rid], fold[rid])
            loss = -np.log(p[np.arange(len(y)), y]).reshape(n, 9).mean(1)
            if name == "base":
                ref = loss
            score(split, "first_nll", name, loss, ref)
        direct = (fit(compact, win, fold, series) - win) ** 2
        for name, v in blocks.items():
            z = np.c_[compact, pool(v)] if v.shape[1] else compact
            loss = (fit(z, win, fold, series) - win) ** 2
            score(split, "winner_brier", name, loss, direct)
            if name == "full":
                full = loss
        for name, v in [("aligned", values), ("rotated", values[peer])]:
            z = np.c_[compact, pool(values), align(v)]
            loss = (fit(z, win, fold, series) - win) ** 2
            score(split, "vs_totals", name, loss, full)
            if name == "aligned":
                matched = loss
            else:
                score(split, "vs_rotated", "aligned", matched, loss)
    pd.DataFrame(rows).to_csv(OUT / "worldshootergear16_scores.csv", index=False, float_format="%.10f")


def run(d, now, age, *args):
    return compare(d, now, age, *args, extension=partial(evaluate, now=now, age=age), all_pairs=True)


if __name__ == "__main__":
    main(extension=run)
