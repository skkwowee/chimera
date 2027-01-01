"""Next recipient of the shooter's firearm damage after a fresh injury. Development only."""

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from worldrelaytrade16 import OUT, data, read


def observations():
    d, _, _, _, _, _, other, x, i, j, aim, clear, fire, step = data(actors=True)
    n = len(d)
    t = np.arange(n)
    end = read()["remaining"][d.source_row.to_numpy()] - 8
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    live = other.copy()
    live[t, j] = True
    recipient = np.full(n, -1)
    when = np.full(n, 999)
    stop = np.full(n, 64)
    early = np.zeros(n, bool)
    for h, key in enumerate(d.key):
        lo, hi = np.searchsorted(log[:, 0], [key, key + 1])
        _, tick, a, v, gun, kind, hp = log[lo:hi].T
        dt = tick - d.clock.iloc[h]
        death = dt[(dt > 0) & (kind == 1)].min(initial=999)
        stop[h] = min(64, end[h], death)
        hit = (kind == 0) & (gun == 1) & (hp > 0) & (a == i[h]) & (v >= 0) & (v < 10) & (v // 5 == j[h] // 5)
        early[h] = (hit & (dt >= -8) & (dt <= 0) & (v != j[h])).any()
        valid = hit & (dt > 0) & (dt <= stop[h])
        if valid.any():
            when[h] = dt[valid].min()
            targets = np.unique(v[valid & (dt == when[h])])
            recipient[h] = targets[0] if len(targets) == 1 else -2
        elif death <= min(64, end[h]):
            recipient[h] = -3
        elif end[h] < 64:
            recipient[h] = -4
    unique = recipient >= 0
    assert live[t[unique], recipient[unique]].all()
    assert (when[unique] > 0).all() and (when[unique] <= stop[unique]).all()
    return d, other, x, i, j, aim, clear, fire, step, recipient, when, early


def run():
    d, m, x, i, j, aim, clear, fire, step, y, when, early = observations()
    n = len(d)
    t = np.arange(n)
    switch = (y >= 0) & (y != j)
    counts = []
    scores = []
    series = np.unique(d.series, return_inverse=True)[1]
    sample = np.random.default_rng(16).integers(series.max() + 1, size=(3000, series.max() + 1))
    groups = np.unique(d.key, return_inverse=True)[1]
    angle = aim[t, i, :]
    sight = clear[t, i, :]
    threat = aim[t, :, i] * clear[t, :, i]
    near = np.exp(-np.linalg.norm(x[:, :, :3] - x[t, i, None, :3], axis=2) / 600)
    swapped = angle[t[:, None], rotate(m)]
    multi = m.sum(1) > 1
    assert (rotate(m)[m & multi[:, None]] != np.where(m & multi[:, None])[1]).all()

    def boot(v):
        return np.bincount(series, weights=v)[sample].sum(1)

    for name, sel in [
        ("all", np.ones(n, bool)),
        ("fresh", ~early),
        ("multiple", multi & ~early),
        ("two_visible", sight[t, j] & (sight & m).any(1) & ~early),
    ]:
        counts.append(
            dict(
                scope=name,
                n=sel.sum(),
                repeat=sum(sel & (y == j)),
                switch=sum(sel & switch),
                ties=sum(sel & (y == -2)),
                death=sum(sel & (y == -3)),
                end=sum(sel & (y == -4)),
                quiet=sum(sel & (y == -1)),
            )
        )
        actual = sel & switch
        den = boot(actual)
        for rule, score in [
            ("nearest", near),
            ("aim", angle),
            ("wrong", swapped),
            ("visible_aim", angle * sight),
            ("threat", threat),
        ]:
            best = np.where(m, score, -1).argmax(1)
            # No accessible candidate falls back to the closest angular target.
            best = np.where(score[t, best] > 0, best, np.where(m, angle, -1).argmax(1))
            correct = best == y
            preference = score[t, best] - score[t, j]
            if rule == "wrong":
                preference = score[t, best] - angle[t, j]
            # Rank a single prospective switch per round without conditioning on later hits.
            rank = np.argsort(-preference, kind="stable")
            rank = rank[sel[rank]]
            calls = rank[np.sort(np.unique(groups[rank], return_index=True)[1])[:100]]
            hits = calls[correct[calls]]
            delta = actual * (correct.astype(int) - (np.where(m, angle, -1).argmax(1) == y).astype(int))
            lo, hi = np.quantile(boot(delta)[den > 0] / den[den > 0], [0.025, 0.975])
            scores.append(
                dict(
                    scope=name,
                    rule=rule,
                    switches=actual.sum(),
                    correct=sum(actual & correct),
                    low=lo,
                    high=hi,
                    calls=len(calls),
                    hits=len(hits),
                    repeat_calls=sum(y[calls] == j[calls]),
                    median_ticks=np.median(when[hits]) if len(hits) else np.nan,
                )
            )
    counts = pd.DataFrame(counts)
    assert (counts.iloc[:, 2:].sum(axis=1) == counts.n).all()
    for suffix, out in [("counts", counts), ("scores", pd.DataFrame(scores))]:
        print(out.to_string(index=False))
        out.to_csv(OUT / f"worldrelaytarget16_{suffix}.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
