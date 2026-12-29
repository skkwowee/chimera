"""Longer follow-up before a competing death. Development spectator only."""

from functools import partial

import numpy as np
import pandas as pd
from worldhold16 import OUT, main
from worldhold16 import run as actors
from worldrepeatwin16 import aggregate, evaluate, fit
from worldsiteaccess16 import distances, features
from worldteamtrade16 import joint


def outcomes(frame, k, stop, horizon):
    with np.load(OUT / "popfire-local.npz") as z:
        log = z["events"]
    target = np.full(len(k), 20)
    follow = np.zeros((len(k), 6), bool)
    for j, (idx, t, plant) in enumerate(zip(frame.trigger_row, frame.trigger_tick, frame.trigger_plant, strict=True)):
        lo, hi = np.searchsorted(log[:, 0], [idx, idx + 1])
        _, tick, s, d, gun, kind, hp = log[lo:hi].T
        dt = tick - t
        active = (dt > 32) & (dt <= 32 + horizon) & (dt <= stop[j]) & (tick < plant)
        death = np.flatnonzero(active & (kind == 1))
        if len(death) == 1:
            q = death[0]
            if gun[q] == 1 and 0 <= s[q] < 10 and 0 <= d[q] < 10 and s[q] // 5 != d[q] // 5:
                if d[q] == k[j]:
                    target[j] = s[q]
                elif s[q] == k[j]:
                    target[j] = 10 + d[q]
        opposing = active & (gun == 1) & (s >= 0) & (s < 10) & (s // 5 != k[j] // 5)
        damage = opposing & (kind == 0) & (hp > 0) & (d == k[j])
        pre = damage & (dt < stop[j])
        if not pre.any():
            continue
        first = dt[pre].min()
        who = np.unique(s[pre & (dt == first)])
        if len(who) > 1:
            follow[j, 5] = True
            continue
        other = (s != who[0]) & (dt > first)
        before = other & (dt < stop[j])
        follow[j, :5] = [
            True,
            (opposing & before & (kind == 2)).any(),
            (damage & before).any(),
            (damage & other).any(),
            target[j] < 10 and target[j] != who[0],
        ]
    return target, follow


def score(args, frame, r, i, y, lag, bank):
    k = args[1]
    n = len(k)
    labels = {span: outcomes(frame, k, args[2], span) for span in (32, 64, 128, 192)}
    ids = np.unique(frame.series, return_inverse=True)[1]
    count = np.bincount(ids)
    sample = np.random.default_rng(16).integers(len(count), size=(3000, len(count)))
    first = frame.trigger_tick.eq(frame.groupby(["series", "demo", "round"]).trigger_tick.transform("min")).to_numpy()
    route = distances(frame, args[7])[0]
    resp = i // 5 != k[r] // 5
    pools = [aggregate(bank["history"][use, 4:], r[use], n) for use in (resp, ~resp)]
    rows = []
    events = []
    counts = []

    def audit(split, fold, series, z, g, a, kill, solo, p, flags, state, mix, pred, win, hp, number):
        sign = 2 * state[:, 1] - 1
        base = np.column_stack(
            [
                state,
                np.log(number[0]),
                np.log(number[1]),
                first,
                first * sign,
                np.column_stack(features(route)) * sign[:, None],
                *pools,
            ]
        )
        direct = fit(base, win, fold, series)
        ref = mix(flags, p, kill, base=base)
        for span, (target, f) in labels.items():
            if span == 32:
                np.testing.assert_array_equal(target, kill)
                assert (f[:, 0] & (target < 20)).sum() == 173
            if split == "series":
                for subset, m in [("all", np.ones(n, bool)), ("multiple", number[0] > 1)]:
                    counts.append(
                        dict(
                            span=span,
                            subset=subset,
                            n=m.sum(),
                            trades=(m & (target < 10)).sum(),
                            repeats=(m & (target >= 10) & (target < 20)).sum(),
                            initial=f[m, 0].sum(),
                            fire=f[m, 1].sum(),
                            second_pre=f[m, 2].sum(),
                            second_inclusive=f[m, 3].sum(),
                            finish=f[m, 4].sum(),
                            ties=f[m, 5].sum(),
                        )
                    )
            prob = p if span == 32 else joint(z, g, a, target, series, fold, competing=True)
            forecast = mix(flags, prob, target, base=base)
            for name, other in dict(direct=direct, short=ref).items():
                err = (forecast - win) ** 2
                diff = err - (other - win) ** 2
                sums = np.bincount(ids, weights=diff)
                lo, hi = np.quantile(sums[sample].sum(1) / count[sample].sum(1), [0.025, 0.975])
                rows.append(
                    dict(
                        split=split,
                        span=span,
                        ref=name,
                        n=n,
                        brier=err.mean(),
                        delta=diff.mean(),
                        low=lo,
                        high=hi,
                        first=diff[first].mean(),
                    )
                )
            for direction, b in enumerate([0, 10]):
                mass = prob[:, b : b + 10].sum(1)
                outcome = (target >= b) & (target < b + 10)
                call = mass >= 0.25
                events.append(
                    dict(
                        split=split,
                        span=span,
                        direction=["trade", "repeat"][direction],
                        events=outcome.sum(),
                        expected=mass.sum(),
                        brier=((mass - outcome) ** 2).mean(),
                        calls=call.sum(),
                        false=(call & ~outcome).sum(),
                        quarter=(call & outcome & (args[2] >= 48)).sum(),
                    )
                )

    evaluate(*args, audit=audit)
    for suffix, data in [("scores", rows), ("events", events), ("counts", counts)]:
        pd.DataFrame(data).to_csv(OUT / f"worldfollowspan16_{suffix}.csv", index=False, float_format="%.10f")


def run(*args):
    actors(*args, audit=partial(score, args[:9]))


if __name__ == "__main__":
    main(extension=run, with_state=True, with_history=True)
