"""Diagnose isolated duels and integrate immediate lethality into helper forecasts. Development only."""

from functools import partial

import numpy as np
import pandas as pd
from scipy.special import expit
from worlddamagejoin16 import OUT, compare, core, development, fit, run, sequence


def causes(tick, u, s, v, first, offset=16):
    d = development()[0]
    ids = (
        d.assign(idx=np.arange(len(d)))
        .groupby(["series", "demo", "round"])
        .idx.transform("min")
        .to_numpy()[core()["r"]]
    )
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    cause = np.full(len(tick), "no_damage", dtype="U24")
    immediate = np.zeros(len(u), bool)
    delay = np.zeros(len(u))
    for k in np.unique(u):
        lo, hi = np.searchsorted(log[:, 0], [ids[k], ids[k] + 1])
        _, stamp, a, b, gun, kind, hp = log[lo:hi].T
        dt = stamp - tick[k] - offset
        legal = (a >= 0) & (b >= 0) & (a // 5 != b // 5) & (dt > 0) & (dt <= 64) & (gun == 1)
        hit = legal & (kind == 0) & (hp > 0)
        if not hit.any():
            continue
        t = dt[hit].min()
        pair = np.unique(np.c_[a, b][hit & (dt == t)], axis=0)
        if len(pair) != 1:
            cause[k] = "ambiguous_first"
            continue
        i, j = pair[0]
        e = np.flatnonzero(first & (u == k))
        assert len(e) == 1 and s[e[0]] == i and v[e[0]] == j
        delay[e] = t
        fatal = legal & (kind == 1) & (b == j) & (dt >= t)
        immediate[e] = (fatal & (dt == t)).any()
        later = hit & (dt > t)
        joins = later & (a != i) & (a != j) & ((b == i) | (b == j))
        if joins.any():
            join = np.unique(np.c_[a, b][joins & (dt == dt[joins].min())], axis=0)
            cause[k] = "joined" if len(join) == 1 else "ambiguous_join"
        elif immediate[e[0]]:
            cause[k] = "immediate"
        elif fatal.any():
            cause[k] = "later_death"
        elif (later & (a == j) & (b == i)).any():
            cause[k] = "return"
        elif (later & (a == i) & (b == j)).any():
            cause[k] = "repeat"
        else:
            cause[k] = "no_more_duel_damage"
    return cause, immediate, delay


def gate(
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
):
    cause, immediate, delay = causes(tick, u, s, v, first)
    assert (immediate <= death).all() and not truth[immediate[edge] & attack].any()
    np.testing.assert_array_equal(cause == "joined", player.sum(1) > 0)
    obs = np.flatnonzero(first)
    mat = np.c_[np.ones(len(u)), z[:, 2:7], z[:, 13:]]

    def binary(y):
        co = fit(mat[obs], y[obs], np.arange(len(obs)), w[:, u[obs]], True, pen=30)
        return expit((mat * co[fold[u]]).sum(1))

    fatal = binary(immediate)
    late = binary(delay > 32)
    r = u[edge]

    def report(name, p):
        pred = byplayer(prob[edge] * p)
        ix = np.flatnonzero(use & (pred.sum(1) >= 0.1))
        ix = ix[np.argsort(tick[ix], kind="stable")]
        _, j = np.unique(g[ix], return_index=True)
        take = ix[j]
        summary = {
            k: int((cause[take] == k).sum())
            for k in [
                "no_damage",
                "ambiguous_first",
                "ambiguous_join",
                "immediate",
                "later_death",
                "return",
                "repeat",
                "no_more_duel_damage",
                "joined",
            ]
        }
        assert sum(summary.values()) == len(take)
        audit.append(
            dict(
                split=split,
                model=name,
                calls=len(take),
                expected=pred[take].sum(),
                first_expected=np.bincount(u, prob, minlength=len(g))[take].sum(),
                late_first=np.bincount(u, delay > 32, minlength=len(g))[take].sum(),
                **summary,
            )
        )

    report("helper", risk)
    for name, timed in [("fatalGate", False), ("clockGate", True)]:

        def design(f, l, timed=timed):
            return (
                np.c_[base, detail, f[edge]] if not timed else np.c_[base, detail, f[edge], l[edge], l[edge] * attack]
            )

        keep = train[~(immediate[edge[train]] & attack[train])]
        chosen, group = np.unique(edge[keep], return_inverse=True)
        co = fit(design(immediate, delay > 32)[keep], truth[keep], group, w[:, u[chosen]], True, pen=30)
        pred = np.zeros(len(edge))
        for f in [0, 1]:
            for l in [0, 1] if timed else [0]:
                m = design(np.full(len(u), f), np.full(len(u), l))
                odds = np.exp((m * co[fold[r]]).sum(1))
                odds[attack & (f == 1)] = 0
                weight = fatal if f else 1 - fatal
                if timed:
                    weight = weight * (late if l else 1 - late)
                pred += weight[edge] * odds / (1 + pool(odds)[edge])
        assess(name, pred)
        report(name, pred)
    tests = [("fatalGate", "helper"), ("clockGate", "helper"), ("clockGate", "fatalGate")]
    compare(rows, meta, g, use, 16, "gate", split, losses, tests, ["intervene", "player"])
    compare(rows, meta, g, use, 16, "gate_win", split, wins, tests + [("clockGate", "direct")], ["winner"])
    print(split, audit[-3], flush=True)


if __name__ == "__main__":
    audit = []
    calls = []
    run(partial(sequence, audit=[], calls=calls, gate=partial(gate, audit=audit)), "worlddamagegate16", sequence=True)
    for key, data in [("causes", audit), ("calls", calls)]:
        pd.DataFrame(data).to_csv(OUT / f"worlddamagegate16_{key}.csv", index=False, float_format="%.10f")
