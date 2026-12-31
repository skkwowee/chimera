"""Rank unordered encounters on identical first pair damage labels. Development only."""

from functools import partial

import numpy as np
import pandas as pd
from worldammotiming16 import OUT, compare, evaluate, joint, main, test
from worldpreaim16 import fit


def assess(d, rid, s, stable, x, g, dst, y, t, block, *, first, extension=None):
    n = len(d)
    series = d.series.to_numpy()
    ids = np.unique(series, return_inverse=True)[1]
    count = np.bincount(ids)
    sample = np.random.default_rng(16).integers(len(count), size=(3000, len(count)))
    z = np.c_[x, block[g], stable[g]]
    src = s[g]
    r = rid[g]
    key = r * 100 + 10 * src + dst
    assert (np.diff(key) > 0).all()
    a = np.flatnonzero(src < dst)
    b = np.searchsorted(key, r[a] * 100 + 10 * dst[a] + src[a])
    np.testing.assert_array_equal(key[b], r[a] * 100 + 10 * dst[a] + src[a])
    group = r[a]
    assert (np.bincount(group) == 20).all()
    tick = np.minimum(first[a], first[b])
    event = tick < 99
    earliest = tick.reshape(n, 20).min(1)
    next_pair = event & (tick == earliest[group])
    unique = next_pair & (np.bincount(group, weights=next_pair)[group] == 1)
    features = np.c_[np.maximum(z[a], z[b]), np.minimum(z[a, 1:], z[b, 1:])]
    print("events,reciprocal ties,next", event.sum(), (event & (first[a] == first[b])).sum(), unique.sum())
    if extension is not None:
        return extension(d, group, src[a], dst[a], features, tick, unique, ids, count, sample)
    rows = []
    for split, rf in [("series", ids % 5), ("maps", np.unique(d["map"], return_inverse=True)[1])]:
        for lead in (16, 32):
            late = event & (tick >= lead)
            target = np.where(y < 10, y + 10 * (t >= lead), 20)
            p = joint(z, g, dst, target, series[rid], rf[rid], competing=True)
            directed = p[g, 10 + dst]
            pair = fit(features, late, rf[group], series[group])
            pair_any = fit(features, event, rf[group], series[group])
            refs = {}
            for name, score in dict(
                direction=np.maximum(directed[a], directed[b]),
                sum=directed[a] + directed[b],
                pair=pair,
                anytime=pair_any,
            ).items():
                pick = score.reshape(n, 20).argmax(1) + np.arange(n) * 20
                assert (group[pick] == np.arange(n)).all()
                for volume in (0.1, 0.2, 0.3):
                    call = []
                    for f in np.unique(rf):
                        pool = pick[rf == f]
                        call.extend(pool[np.argsort(-score[pool], kind="stable")[: round(len(pool) * volume)]])
                    call = np.asarray(call)
                    good = np.zeros(n)
                    good[group[call]] = late[call]
                    if name == "direction":
                        refs[volume] = good
                    diff = good - refs[volume]
                    sums = np.bincount(ids, weights=diff)
                    lo, hi = np.quantile(sums[sample].sum(1) / count[sample].sum(1), [0.025, 0.975])
                    rows.append(
                        dict(
                            split=split,
                            lead=lead,
                            model=name,
                            volume=volume,
                            calls=len(call),
                            eligible_rounds=np.unique(group[late]).size,
                            anytime=event[call].sum(),
                            miss=(~event[call]).sum(),
                            short=(event[call] & ~late[call]).sum(),
                            timely=late[call].sum(),
                            next_timely=(unique[call] & late[call]).sum(),
                            gain=diff.mean(),
                            low=lo,
                            high=hi,
                            pair_expected=pair[call].sum(),
                        )
                    )
    pd.DataFrame(rows).to_csv(OUT / "worldencounter16_scores.csv", index=False, float_format="%.10f")


def bridge(*args, first):
    return test(*args, first=first, extension=partial(assess, first=first))


def run(d, now, *args):
    return compare(
        d, now, *args, extension=partial(evaluate, now=now, with_time=True, extension=bridge), all_pairs=True
    )


if __name__ == "__main__":
    main(extension=run)
