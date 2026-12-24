"""Development only. Time since gunfire after a lull, without filtering by later source survival."""

import numpy as np
import pandas as pd
from crocoiteeuclaseaixclock16 import OUT, compare, fit, folds, prepare, rounds


def signals(d, n, i, u, r):
    lag = np.full((len(i), 3), 999)
    age = np.full(len(i), -1)
    for rid, start, _, _frames, e in rounds(d):
        j = np.flatnonzero(r == rid)
        if not len(j):
            continue
        now = n["tick"][i[j]] - start
        age[j] = now
        gun = e[:, :, 4]
        anyshot = gun.any(1)
        hist = np.r_[0, anyshot.cumsum()]
        tick = np.arange(len(gun))
        onset = (tick >= 32) & (hist[tick] == hist[(tick - 32).clip(0)]) & (gun.sum(1) == 1)
        t = np.flatnonzero(onset)
        if not len(t):
            continue
        slot = gun[t].argmax(1)
        gap = now[:, None] - t
        side = slot // 5 == u[j, None] // 5
        for col, mask in enumerate([~side, side & (slot != u[j, None]), slot == u[j, None]]):
            lag[j, col] = np.where(mask & (gap >= 0), gap, 999).min(1)
    assert (age >= 0).all()
    return age, lag


def main():
    b, d, src, n, i, u, r, state, damage, targets, first, death, _, _ = prepare()
    age, lag = signals(d, n, i, u, r)
    keep = age >= 95
    i, r, state, damage, lag, first, death = [x[keep] for x in (i, r, state, damage, lag, first, death)]
    bins = lag[:, :, None] // 16 == np.arange(4)
    enemy, team, own = bins.transpose(1, 0, 2)
    base = np.c_[state, damage, own]
    context = np.c_[base, team]
    time = np.c_[context, enemy]
    pooled = np.c_[context, enemy.any(1)]
    rng = np.random.default_rng(22)
    wrong = np.take_along_axis(enemy, (np.arange(4) + rng.integers(1, 4, size=int(r.max()) + 1)[r, None]) % 4, axis=1)
    models = dict(
        base=base, team=context, pooled=pooled, time=time, wrong=np.c_[context, wrong], opponent=np.c_[base, enemy]
    )
    outcomes = {str(h): (first <= h) & (first < death) for h in (16, 32, 64)}
    for tag, mask in [("none", ~bins.any((1, 2)))] + [(str(k), enemy[:, k]) for k in range(4)]:
        print(tag, mask.sum(), [int(y[mask].sum()) for y in outcomes.values()])
    rows = []
    for k, tr, te in folds(b, src):
        assert not tr[te[i], i].any()
        w = tr[:, i].astype("f") / np.bincount(r)[r].astype("f")
        vals = {}
        for tag, x in models.items():
            vals[tag] = np.stack([(fit(x, y, w, te[i]) - y) ** 2 for y in outcomes.values()], 1)
        for scope, take in dict(all=i >= 0, enemy=enemy.any(1), none=~bins.any((1, 2))).items():
            compare(
                rows,
                d,
                r,
                take,
                0,
                scope,
                k[:-1],
                vals,
                [
                    ("time", "team"),
                    ("time", "pooled"),
                    ("time", "wrong"),
                    ("time", "opponent"),
                    ("pooled", "team"),
                    ("team", "base"),
                ],
                list(outcomes),
            )
        print(k, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseaixlag.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
