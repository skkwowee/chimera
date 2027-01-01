"""Does gaining a firing line help anticipate delayed switches? Development only."""

import numpy as np
import pandas as pd
from worldrelaytarget16 import OUT, observations, read, rotate
from worldrelaytrade16 import rays
from worldrelaywho16 import choose


def run():
    d, m, x, i, j, aim, clear, fire, step, y, when, early = observations()
    z = read()
    src = d.source_row.to_numpy()
    old = z["x"][src, np.flatnonzero(z["off"] == 0).item()]
    clock = (z["tick"][src] - z["start"][src]) / 64
    del z
    t = np.arange(len(d))
    assert (old[t, i, 5] > 0).all() and (old[:, :, 5][m] > 0).all()

    def prior(pose):
        wall, smoke = rays(d, pose, clock)
        return (wall & ~smoke & (old[:, :, 14, None] < 0.1))[t, :, i]

    before = prior(old)
    frozen = old.copy()
    frozen[:, :, :3] = x[:, :, :3]
    frozen[:, :, 11] = x[:, :, 11]
    static = prior(frozen)
    wrong = before[t[:, None], rotate(m)]
    line = clear[t, :, i]
    focus = aim[t, :, i]
    angle = aim[t, i, :]
    access = angle * clear[t, i, :]
    best = np.where(m, access, -1).argmax(1)
    best = np.where(access[t, best] > 0, best, np.where(m, angle, -1).argmax(1))
    assert m[t, best].all()
    base = np.c_[
        np.full(len(t), 4),
        angle[t, j],
        angle[t, best],
        access[t, j],
        access[t, best],
        line[t, best],
        focus[t, best],
        (line * focus)[t, best],
        (m * line * focus).max(1),
        fire[t, best],
        step[t, best],
        fire[t, i],
        x[t, j, 5] / 100,
        m.sum(1) / 4,
    ]

    def change(prev):
        gained = m & line & ~prev
        lost = m & ~line & prev
        return np.c_[
            gained[t, best], lost[t, best], (gained * focus).max(1), (lost * focus).max(1), gained.any(1), lost.any(1)
        ]

    ids = np.flatnonzero(~early)
    features = np.c_[base, change(before), change(static), change(wrong)][ids]
    masks = np.c_[np.ones((4, base.shape[1])), np.repeat(np.eye(4)[:, 1:], 6, axis=1)]
    names = ["current", "history", "fixed_positions", "rotated_prior"]
    n = len(ids)
    groups = np.unique(d.key.to_numpy()[ids], return_inverse=True)[1]
    series = np.unique(d.series.to_numpy()[ids], return_inverse=True)[1]
    wt = 1 / np.bincount(groups)[groups]
    rounds = np.unique(groups).size
    fold = series % 5
    order = np.lexsort((ids, d.clock.to_numpy()[ids]))
    correct = best[ids] == y[ids]
    truth = correct & (when[ids] >= 16)
    possible = (y[ids] >= 0) & (y[ids] != j[ids]) & (when[ids] >= 16)
    assert np.unique(groups[possible]).size == 74 and (truth <= possible).all()

    def fit(rows):
        sub = fold[rows]
        splits = [(sub != f, sub == f) for f in np.unique(sub)]
        a = features[rows]
        return choose(
            np.stack([a, np.zeros_like(a)], axis=1),
            np.ones((len(a), 2), bool),
            np.ones(len(a), bool),
            np.stack([truth[rows], ~truth[rows]], axis=1),
            wt[rows],
            splits,
            masks,
        )[:, :, 0]

    pred = fit(np.ones(n, bool))
    calls = [[] for _ in names]

    def first(rows, p, level):
        sel = rows[p[rows] >= level]
        return sel[np.unique(groups[sel], return_index=True)[1]]

    for f in np.unique(fold):
        tr = fold != f
        q = pred.copy()
        q[:, tr] = fit(tr)
        train = order[tr[order]]
        test = order[~tr[order]]
        budget = np.unique(groups[train]).size // 20
        for h, p in enumerate(q):
            threshold = 1.01
            for level in np.arange(1000, 0, -1) / 1000:
                if (~truth[first(train, p, level)]).sum() > budget:
                    break
                threshold = level
            calls[h].extend(first(test, p, threshold))
    sample = np.random.default_rng(16).integers(series.max() + 1, size=(3000, series.max() + 1))

    def boot(v):
        return np.bincount(series, weights=wt * v)[sample].sum(1)

    rows = []
    for h, name in enumerate(names):
        sel = np.array(calls[h], int)
        assert len(sel) == np.unique(groups[sel]).size
        hit = sel[truth[sel]]
        loss = (truth - pred[h]) ** 2
        diff = loss - (truth - pred[0]) ** 2
        lo, hi = np.quantile(boot(diff) / boot(1), [0.025, 0.975])
        rows.append(
            dict(
                model=name,
                n=n,
                rounds=rounds,
                positive=truth.sum(),
                brier=np.average(loss, weights=wt),
                delta=np.average(diff, weights=wt),
                low=lo,
                high=hi,
                calls=len(sel),
                expected=pred[h, sel].sum(),
                hits=len(hit),
                too_soon=correct[sel].sum() - len(hit),
                false20=20 * (len(sel) - len(hit)) / rounds,
                coverage=len(hit) / 74,
                lead=np.median(when[ids[hit]]) if len(hit) else np.nan,
            )
        )
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    out.to_csv(OUT / "worldrelayopening16_scores.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    run()
