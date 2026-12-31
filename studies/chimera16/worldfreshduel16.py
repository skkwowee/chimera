"""Forecast the first firearm damage between two living opponents. Development only."""

from functools import partial

import numpy as np
import pandas as pd
from worldencounter16 import OUT, assess, compare, evaluate, fit, main, test


def prior_age(d, group, left, right):
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    assert (np.diff(log[:, 0]) >= 0).all()
    ages = np.full((len(d), 10, 10), np.inf)
    for h, (row, t) in enumerate(zip(d.trigger_row, d.trigger_tick, strict=True)):
        lo, hi = np.searchsorted(log[:, 0], [row, row + 1])
        _, tick, s, v, gun, kind, hp = log[lo:hi].T
        ok = (tick <= t) & (s >= 0) & (s < 10) & (v >= 0) & (v < 10) & (gun == 1) & (kind == 0) & (hp > 0)
        np.minimum.at(ages[h], (s[ok], v[ok]), t - tick[ok])
    return np.minimum(ages[group, left, right], ages[group, right, left])


def score(
    d,
    group,
    left,
    right,
    x,
    tick,
    unique,
    ids,
    count,
    sample,
    *,
    experiment=None,
    reference=None,
    output="worldfreshduel16_scores.csv",
):
    n = len(d)
    age = prior_age(d, group, left, right)
    fresh = np.isinf(age)
    event = tick < 99
    series = d.series.to_numpy()[group]
    assert fresh.reshape(n, 20).any(1).all()
    print(
        "rounds, prior pairs, rounds with prior, repeat hits, recent repeat hits",
        n,
        (~fresh).sum(),
        (~fresh).reshape(n, 20).any(1).sum(),
        (event & ~fresh).sum(),
        (event & (age <= 64)).sum(),
    )
    designs = experiment(d, group, left, right, x, fresh, tick) if experiment else None
    rows = []
    for split, rf in [("series", ids % 5), ("maps", np.unique(d["map"], return_inverse=True)[1])]:
        for lead in (16, 32):
            late = event & (tick >= lead)
            goal = late & fresh
            base = fit(x, late, rf[group], series)
            if designs is None:
                refit = np.zeros_like(base)
                refit[fresh] = fit(x[fresh], late[fresh], rf[group][fresh], series[fresh])
                models = dict(original=base, filter=base, refit=refit)
            else:
                models = dict(filter=base)
                for key, features in designs.items():
                    models[key] = fit(np.c_[x, features], late, rf[group], series)
            refs = {}
            for name, p in sorted(models.items(), key=lambda item: reference is not None and item[0] != reference):
                rank = p if name == "original" else np.where(fresh, p, -np.inf)
                pick = rank.reshape(n, 20).argmax(1) + 20 * np.arange(n)
                assert np.isfinite(rank[pick]).all()
                for volume in (0.1, 0.2, 0.3):
                    calls = []
                    for f in np.unique(rf):
                        pool = pick[rf == f]
                        calls.extend(pool[np.argsort(-rank[pool], kind="stable")[: round(len(pool) * volume)]])
                    c = np.asarray(calls)
                    good = np.zeros(n)
                    good[group[c]] = goal[c]
                    if name == (reference or next(iter(models))):
                        refs[volume] = good
                    sums = np.bincount(ids, weights=good - refs[volume])
                    lo, hi = np.quantile(sums[sample].sum(1) / count[sample].sum(1), [0.025, 0.975])
                    rows.append(
                        dict(
                            split=split,
                            lead=lead,
                            model=name,
                            volume=volume,
                            calls=len(c),
                            prior=(~fresh[c]).sum(),
                            repeat_timely=(late[c] & ~fresh[c]).sum(),
                            fresh_timely=goal[c].sum(),
                            next_fresh=(goal[c] & unique[c]).sum(),
                            short=(event[c] & ~late[c]).sum(),
                            miss=(~event[c]).sum(),
                            fresh_expected=p[c][fresh[c]].sum(),
                            eligible=np.unique(group[goal]).size,
                            low=lo,
                            high=hi,
                        )
                    )
    df = pd.DataFrame(rows)
    print(df.query("lead==32 and volume==.2").to_string(index=False))
    df.to_csv(OUT / output, index=False, float_format="%.10f")


def bridge(*args, first):
    return test(*args, first=first, extension=partial(assess, first=first, extension=score))


def run(d, now, *args):
    return compare(
        d, now, *args, extension=partial(evaluate, now=now, with_time=True, extension=bridge), all_pairs=True
    )


if __name__ == "__main__":
    main(extension=run)
