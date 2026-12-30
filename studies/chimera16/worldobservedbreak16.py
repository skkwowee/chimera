"""Observed static sight changes 250 ms after the return hit. Development spectators."""

import numpy as np
import pandas as pd
from scipy.special import expit
from worldfreshhp16 import refresh
from worldhitrelay16 import OUT, cohort, degrees, joint, main, poses, rays
from worldrelaywin16 import deaths, distances, features, fit
from worldvictimcue16 import cues


def run(frame, k, stop, g, a, truth, models, now, age, *, offset=16, audit=None):
    j, hit, shooter, _, _ = cohort(frame, k, stop)
    valid = np.bincount(g)[j] > 1
    assert valid.sum() == 1033
    early = valid & (stop[j] <= hit + offset)
    early_victim, _ = deaths(frame.iloc[j[early]], stop[j[early]], hit[early])
    print("early stops / unique deaths", early.sum(), (early_victim < 10).sum(), flush=True)
    keep = valid & ~early
    j, hit, s = j[keep], hit[keep], shooter[keep]
    d = frame.iloc[j].reset_index(drop=True)
    n = len(j)
    row = np.arange(n)
    b = k[j]
    cut = hit + offset
    clock = age[j] - 32
    old, t0 = poses(d, now[j], hit)
    x, t1 = poses(d, now[j], cut)
    fallback = t1 < t0
    x[fallback] = old[fallback]
    t1[fallback] = t0[fallback]
    assert ((t0 <= hit) & (t0 <= t1) & (t1 <= cut)).all()
    live = x[:, :, 5] > 0
    np.testing.assert_array_equal(live, old[:, :, 5] > 0)
    hp = refresh(d, cut, cut - t1, x)
    victim, _ = deaths(d, stop[j], hit)
    assert live[victim < 10, victim[victim < 10]].all()
    u, v = np.where(live)

    def duel(p, t):
        wall, smoke = rays(d, p, (clock + t) / 64)
        ready = wall & ~smoke & (p[:, :, 14, None] < 0.1)
        aim = np.exp(-degrees(p) / 16) * ready
        return np.c_[wall[row, s, b], wall[row, b, s]], np.c_[aim[row, s, b], aim[row, b, s]]

    first, initial = duel(old, t0)
    last, current = duel(x, t1)
    lost = first & ~last
    gained = last & ~first
    assert not (lost | gained)[t1 <= hit].any()
    print(
        "retained / updated after hit / exact / fresh both / breaks / openings",
        n,
        (t1 > hit).sum(),
        (cut == t1).sum(),
        ((cut - t1 <= 4) & (hit - t0 <= 4)).sum(),
        lost.any(1).sum(),
        gained.any(1).sum(),
        flush=True,
    )

    def assign(m):
        return np.c_[m[u] * (v == s[u])[:, None], m[u] * (v == b[u])[:, None]]

    own = np.arange(10) // 5 != b[:, None] // 5
    state = [np.ones(n), b >= 5, (clock + cut) / 6400]
    for mask in (own, ~own):
        use = live & mask
        state.extend([use.sum(1), (hp * use).sum(1), (x[:, :, 6] * use).sum(1) / 100, (x[:, :, 7] * use).sum(1) / 5000])
    roles = np.where(np.arange(10) == b[:, None], 0, np.where(np.arange(10) == s[:, None], 1, np.where(own, 2, 3)))
    obs = np.where(victim == 10, 4, roles[row, victim % 10])
    sight, fire, damage = cues(d, cut, clock + cut, x, cut - t1)
    timing = np.c_[(cut - t1) / 16, (hit - t0) / 16, (t1 > hit)]
    base = np.c_[
        np.ones(len(u)),
        own[u, v],
        v == s[u],
        v == b[u],
        hp[u, v],
        x[u, v, 14] / 3,
        fire[u, v],
        damage[u, v],
        assign(timing),
    ]
    stale = np.c_[base, assign(np.c_[first, initial])]
    latest = np.c_[base, assign(np.c_[last, current])]
    change = np.c_[lost, gained]
    mats = dict(
        stale=stale,
        current=latest,
        change=np.c_[latest, assign(change)],
        rich=np.c_[latest, sight[u, v]],
        full=np.c_[latest, sight[u, v], assign(change)],
    )
    refs = dict(stale="stale", current="stale", change="current", rich="current", full="rich")
    summary = np.zeros((n, 4, 12))
    np.maximum.at(summary, (u, roles[u, v]), np.c_[sight[u, v], fire[u, v], damage[u, v]])
    direct = np.c_[
        np.column_stack(state),
        np.column_stack(features(distances(d, x)[0])) * np.where(b >= 5, 1, -1)[:, None],
        hp[row, s],
        hp[row, b],
        0.25 * summary.reshape(n, -1),
        0.25 * np.c_[timing, last, current, change],
    ]
    win = d.win.to_numpy() == (b >= 5)
    if audit is not None:
        return audit(
            d.assign(forecast_tick=d.trigger_tick + cut),
            u,
            v,
            mats["rich"],
            direct,
            victim,
            roles,
            obs,
            win,
            stop[j] - hit,
        )
    series = d.series.to_numpy()
    ids = np.unique(series, return_inverse=True)[1]
    samples = np.random.default_rng(16).integers(ids.max() + 1, size=(3000, ids.max() + 1))

    def interval(diff, m):
        num = np.bincount(ids, weights=diff * m)
        denom = np.bincount(ids, weights=m)
        return np.quantile(num[samples].sum(1) / denom[samples].sum(1), [0.025, 0.975])

    rows = []
    for split, fold in [("series", ids % 5), ("maps", np.unique(d["map"], return_inverse=True)[1])]:
        errors = dict(direct=(fit(direct, win, fold, series) - win) ** 2)
        _, coef = fit(np.c_[direct, np.eye(5)[obs, :4]], win, fold, series, coefficients=True)
        branches = expit((coef[:, :-4] * direct).sum(1)[:, None] + np.c_[coef[:, -4:], np.zeros(n)])
        losses = {}
        for name, mat in mats.items():
            q = joint(mat, u, v, victim, series, fold)
            weights = np.column_stack([(q[:, :10] * (roles == idx)).sum(1) for idx in range(4)] + [q[:, 10]])
            np.testing.assert_allclose(weights.sum(1), 1)
            errors[name] = ((weights * branches).sum(1) - win) ** 2
            losses[name] = -np.log(q[row, victim])
            ref = refs[name]
            for group, m in dict(
                all=np.ones(n, bool), updated=t1 > hit, fresh=(cut - t1 <= 4) & (hit - t0 <= 4)
            ).items():
                delta = losses[name] - losses[ref]
                lo, hi = interval(delta, m)
                diff = errors[name] - errors["direct"]
                low, high = interval(diff, m)
                call = (q[:, :10].max(1) >= 0.7) & m
                right = q[:, :10].argmax(1) == victim
                rows.append(
                    dict(
                        split=split,
                        group=group,
                        model=name,
                        ref=ref,
                        n=m.sum(),
                        deaths=(m & (victim < 10)).sum(),
                        breaks=(m & lost.any(1)).sum(),
                        loss=losses[name][m].mean(),
                        delta=delta[m].mean(),
                        lo=lo,
                        hi=hi,
                        brier=errors[name][m].mean(),
                        vs_direct=diff[m].mean(),
                        low=low,
                        high=high,
                        calls=call.sum(),
                        expected=q[call, :10].max(1).sum(),
                        false=(call & ~right).sum(),
                        quarter=(call & right & (stop[j] - cut >= 16)).sum(),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "worldobservedbreak16_scores.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main(extension=run, with_state=True)
