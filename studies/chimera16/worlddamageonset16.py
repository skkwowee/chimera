"""Separate imminent gun damage, fresh pair contact and helper entry. Development only."""

from functools import partial

import numpy as np
import pandas as pd
from worlddamagegate16 import OUT, causes, compare, run, sequence


def onset(
    rows,
    split,
    meta,
    g,
    use,
    tick,
    u,
    s,
    v,
    first,
    death,
    z,
    w,
    fold,
    edge,
    attack,
    truth,
    train,
    h,
    ids,
    base,
    detail,
    prob,
    risk,
    pool,
    byplayer,
    player,
    lead,
    assess,
    losses,
    wins,
    audit,
    offset=16,
    separate=False,
):
    cause, _, delay = causes(tick, u, s, v, first, offset)

    def total(x):
        return np.bincount(u, x, minlength=len(g))

    when = total(delay) / 64
    joined = total(lead)
    fresh = ~z[:, 7:11].any(1)
    idx = np.full((len(g), 10, 10), -1)
    idx[u, s, v] = np.arange(len(u))
    rev = idx[u, v, s]
    np.testing.assert_array_equal(rev[rev], np.arange(len(u)))
    np.testing.assert_array_equal(fresh, fresh[rev])
    team = total(prob * pool(risk))
    actual = player.sum(1) > 0
    np.testing.assert_array_equal(actual, cause == "joined")
    hit = total(first) > 0
    assert (when[hit] > 0).all()

    def top(p):
        order = np.argsort(-p, kind="stable")
        k, j = np.unique(u[order], return_index=True)
        result = np.zeros(len(g), int)
        result[k] = order[j]
        return result

    rounds = len(np.unique(g[use]))
    series = pd.factorize(meta.series.to_numpy()[g])[0]
    present = np.unique(series[use])
    draws = np.random.default_rng(16).choice(present, size=(2000, len(present)))

    def boot(ix):
        return np.bincount(series[ix], minlength=len(meta))[draws].sum(1)

    def report(name, p, y, seconds):
        assert (p[use] <= 1 + 1e-8).all()
        for cutoff in [0.1, 0.25, 0.5, 0.7, 0.8, 0.9]:
            seq = np.flatnonzero(use & (p >= cutoff))
            seq = seq[np.argsort(tick[seq], kind="stable")]
            _, j = np.unique(g[seq], return_index=True)
            sel = seq[j]
            ok = sel[y[sel]]
            n = boot(sel)
            valid = n > 0
            limits = np.quantile(boot(ok)[valid] / n[valid], [0.025, 0.975]) if valid.any() else [np.nan, np.nan]
            audit.append(
                dict(
                    split=split,
                    model=name,
                    cutoff=cutoff,
                    rounds=rounds,
                    calls=len(sel),
                    coverage=len(sel) / rounds,
                    hits=len(ok),
                    errors=len(sel) - len(ok),
                    expected=p[sel].sum(),
                    quarter=(seconds[ok] >= 0.25).sum(),
                    half=(seconds[ok] >= 0.5).sum(),
                    median_s=np.median(seconds[ok]) if len(ok) else np.nan,
                    precision_low=limits[0],
                    precision_high=limits[1],
                    nonempty=valid.sum(),
                    helpers=actual[ok].sum(),
                    fresh_hits=(total(first * fresh)[ok]).sum(),
                )
            )

    report("damage", total(prob), hit, when)
    report("fresh", total(prob * fresh), total(first * fresh) > 0, when)
    report("helper", team, actual, joined)
    choices = [("pair", np.ones(len(u), bool)), ("freshPair", fresh)]
    if separate:
        choices.append(("continuation", ~fresh))
    for name, select in choices:
        pair = top((prob + prob[rev]) * select)
        report(
            name, (prob[pair] + prob[rev[pair]]) * select[pair], (first[pair] | first[rev[pair]]) & select[pair], when
        )
    directed = top(prob)
    report("directed", prob[directed], first[directed], when)

    # Unordered pair scores against a direction-blind proximity baseline with matched total event mass.
    def score(p):
        err = p - first
        pair = err + err[rev]
        return np.c_[total(pair**2) / 2 + total(err) ** 2, (total(err * fresh)) ** 2]

    prox = z[:, 6] + z[rev, 6]
    near = total(prob)[u] * prox / total(prox)[u]
    uniform = total(prob)[u] / total(np.ones(len(u)))[u]
    compare(
        rows,
        meta,
        g,
        use,
        offset,
        "onset",
        split,
        {"model": score(prob), "near": score(near), "uniform": score(uniform)},
        [("model", "near"), ("model", "uniform")],
        ["pair", "fresh"],
    )
    print(split, hit[use].sum(), total(first * fresh)[use].sum(), flush=True)


if __name__ == "__main__":
    audit = []
    run(partial(sequence, audit=[], calls=[], gate=partial(onset, audit=audit)), "worlddamageonset16", sequence=True)
    pd.DataFrame(audit).to_csv(OUT / "worlddamageonset16_calls.csv", index=False, float_format="%.10f")
