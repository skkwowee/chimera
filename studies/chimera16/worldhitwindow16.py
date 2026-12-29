"""Integrate forecast first damage side and timing into round value. Development only."""

from functools import partial

import numpy as np
import pandas as pd
from worldhold16 import OUT, joint, main
from worldhold16 import run as actors
from worldrepeatwin16 import aggregate, evaluate, fit
from worldsiteaccess16 import distances, features


def score(args, frame, r, i, y, lead, bank):
    k = args[1]
    n = len(k)
    row = np.arange(n)
    ids = np.unique(frame.series, return_inverse=True)[1]
    counts = np.bincount(ids)
    sample = np.random.default_rng(16).integers(len(counts), size=(3000, len(counts)))
    first = frame.trigger_tick.eq(frame.groupby(["series", "demo", "round"]).trigger_tick.transform("min")).to_numpy()
    route = distances(frame, args[7])[0]
    x = bank["history"]
    resp = i // 5 != k[r] // 5
    pools = [aggregate(x[use, 4:], r[use], n) for use in (resp, ~resp)]
    target = np.where(y < 10, y + 10 * (lead >= 16), 20)
    assert ((target < 20) == (lead > 0)).all()
    code = np.arange(21)
    side = code % 10 // 5 != k[:, None] // 5
    event = code < 20
    group = np.stack([side & event, ~side & event], axis=2).astype(float)
    timed = np.concatenate([group * (code < 10)[None, :, None], group * (code >= 10)[None, :, None]], axis=2)
    assert (timed.sum(2) == event).all()
    rows = []
    transitions = []

    def audit(split, fold, series, z, g, a, kill, solo, p, flags, state, mix, pred, win, hp, number):
        sign = 2 * state[:, 1] - 1
        pressure = np.c_[
            state,
            np.log(number[0]),
            np.log(number[1]),
            first,
            first * sign,
            np.column_stack(features(route)) * sign[:, None],
        ]
        q = joint(x, r, i, target, series, fold, competing=True)
        raw = joint(x, r, i, y, series, fold)
        pooled = np.c_[q[:, :10] + q[:, 10:20], q[:, 20]]
        np.testing.assert_allclose(pooled.sum(1), 1)
        for name, v in dict(raw=raw, pooled=pooled).items():
            transitions.append(
                dict(
                    split=split,
                    model=name,
                    n=n,
                    near=(target < 10).sum(),
                    later=((target >= 10) & (target < 20)).sum(),
                    nll=-np.log(v[row, y]).mean(),
                    brier=((1 - v[:, 10] - (y < 10)) ** 2).mean(),
                    correct=(v[:, :10].argmax(1) == y).sum(),
                )
            )
        for context, base in dict(pressure=pressure, detailed=np.column_stack([pressure, *pools])).items():
            forecasts = dict(
                direct=fit(base, win, fold, series),
                trade=mix(flags, p, kill, base=base),
                damage=mix(group[:, np.r_[0:10, 20]], raw, y, base=base),
                pooled=mix(group, q, target, base=base),
                timed=mix(timed, q, target, base=base),
                reversed=mix(timed, q, target, timed[:, :, [2, 3, 0, 1]], base=base),
            )
            errors = {key: (v - win) ** 2 for key, v in forecasts.items()}
            for name, ref in [
                ("trade", "direct"),
                ("damage", "direct"),
                ("pooled", "damage"),
                ("timed", "pooled"),
                ("timed", "direct"),
                ("timed", "trade"),
                ("reversed", "timed"),
            ]:
                diff = errors[name] - errors[ref]
                sums = np.bincount(ids, weights=diff)
                lo, hi = np.quantile(sums[sample].sum(1) / counts[sample].sum(1), [0.025, 0.975])
                rows.append(
                    dict(
                        split=split,
                        context=context,
                        model=name,
                        ref=ref,
                        n=n,
                        brier=errors[name].mean(),
                        baseline=errors[ref].mean(),
                        delta=diff.mean(),
                        low=lo,
                        high=hi,
                        first=diff[first].mean(),
                    )
                )

    evaluate(*args, audit=audit)
    for suffix, data in [("scores", rows), ("actors", transitions)]:
        pd.DataFrame(data).to_csv(OUT / f"worldhitwindow16_{suffix}.csv", index=False, float_format="%.10f")


def run(*args):
    actors(*args, audit=partial(score, args[:9]))


if __name__ == "__main__":
    main(extension=run, with_state=True, with_history=True)
