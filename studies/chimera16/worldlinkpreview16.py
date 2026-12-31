"""First out-of-fold alerts before both kills in a linked return. Spectator development only."""

from functools import partial

import numpy as np
import pandas as pd
from worldlinkreply16 import OUT, run, study


def timing(d, log, linked, src, v):
    first, second, damage = np.zeros((3, len(d)), int)
    prior = np.zeros(len(d), bool)
    for j in np.flatnonzero(linked):
        key = d.trigger_row.iloc[j]
        lo, hi = np.searchsorted(log[:, 0], [key, key + 1])
        _, tick, a, b, _, kind, hp = log[lo:hi].T
        dt = tick - d.trigger_tick.iloc[j]
        times = np.unique(dt[(dt > 0) & (dt <= 128) & (kind == 1)])
        first[j], second[j] = times[:2]
        attacker, responder = src[j]
        victim = v[j, 0]
        assert attacker == v[j, 1] and len({attacker, responder, victim}) == 3
        involved = ((a == attacker) & ((b == responder) | (b == victim))) | (
            (b == attacker) & ((a == responder) | (a == victim))
        )
        hit = involved & (kind == 0) & (hp > 0)
        prior[j] = (hit & (dt <= 0) & (dt > -64)).any()
        forward = dt[hit & (dt > 0) & (dt <= first[j])]
        # Do not credit a clean warning if damage onset is unobserved.
        if len(forward) and not prior[j]:
            damage[j] = forward.min()
    assert ((first[linked] > 0) & (second[linked] > first[linked]) & (second[linked] <= 128)).all()
    return first, second, damage, prior


def choose(score, rounds, tick, cut):
    ix = np.flatnonzero(score >= cut)
    order = ix[np.lexsort((tick[ix], rounds[ix]))]
    return order[np.unique(rounds[order], return_index=True)[1]]


def audit(split, d, ids, rounds, log, q, c, aa, bb, good, linked, src, v, p, bank, *, out):
    n = len(d)
    tick = d.trigger_tick.to_numpy()
    first, second, damage, prior = timing(d, log, linked, src, v)
    positive = len(np.unique(rounds[linked]))
    sample = np.random.default_rng(16).integers(ids.max() + 1, size=(3000, ids.max() + 1))
    total = np.bincount(ids, weights=1 / np.bincount(rounds)[rounds])
    assert np.all(q[1:] >= q[:-1])
    truth = np.full(n, -1)
    truth[q[good]] = np.flatnonzero(good)
    assert np.array_equal(truth >= 0, linked)
    assert np.array_equal(aa[good], src[q[good], 0]) and np.array_equal(bb[good], v[q[good], 0])
    for name, prob in bank.items():
        mass = p * prob
        named = np.zeros((n, 10))
        np.add.at(named, (q, c), mass)
        best = np.zeros(n)
        np.maximum.at(best, q, mass)
        index = np.full(n, len(q))
        top = np.flatnonzero(mass == best[q])
        np.minimum.at(index, q[top], top)
        assert (index < len(q)).all()
        forecasts = dict(
            any=(named.sum(1), linked),
            named=(named.max(1), linked & (named.argmax(1) == src[:, 1])),
            exact=(best, index == truth),
        )
        for task, (score, correct) in forecasts.items():
            for cut in [0.025, 0.05, 0.10, 0.15, 0.20]:
                ix = choose(score, rounds, tick, cut)
                assert len(ix) == len(np.unique(rounds[ix]))
                ok = ix[correct[ix]]
                misses = ix[~correct[ix]]
                count = np.bincount(ids[ix], minlength=len(total))
                successes = np.bincount(ids[ok], minlength=len(total))
                denom = count[sample].sum(1)
                num = successes[sample].sum(1)
                valid = denom > 0
                lo, hi = np.quantile(num[valid] / denom[valid], [0.025, 0.975]) if valid.any() else (None, None)
                out.append(
                    dict(
                        split=split,
                        task=task,
                        model=name,
                        cut=cut,
                        rounds=len(np.unique(rounds)),
                        positive=positive,
                        calls=len(ix),
                        correct=len(ok),
                        false=len(misses),
                        false_per100=100 * len(misses) / len(np.unique(rounds)),
                        expected=score[ix].sum(),
                        precision=len(ok) / len(ix) if len(ix) else None,
                        low=lo,
                        high=hi,
                        coverage=len(ok) / positive,
                        first_s=np.median(first[ok]) / 64 if len(ok) else None,
                        reply_s=np.median(second[ok]) / 64 if len(ok) else None,
                        early=(first[ok] >= 32).sum(),
                        early_reply=(second[ok] >= 32).sum(),
                        prior=prior[ok].sum(),
                        clean=(damage[ok] >= 32).sum(),
                    )
                )
        print(split, name, "max", *(round(t[0].max(), 3) for t in forecasts.values()), flush=True)


if __name__ == "__main__":
    output = []
    run(extension=partial(study, extension=partial(audit, out=output)))
    pd.DataFrame(output).to_csv(OUT / "worldlinkpreview16_scores.csv", index=False, float_format="%.10f")
