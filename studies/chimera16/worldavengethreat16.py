"""Incoming fire and first damage or kill under multiple threats. Development only."""

from functools import partial

import numpy as np
import pandas as pd
from worldavengeallpair16 import OUT, compare, fit, rotate, run, wrapper
from worldbroad16 import core, development


def history(tick, u, s, v):
    d = development()[0]
    ids = (
        d.assign(idx=np.arange(len(d)))
        .groupby(["series", "demo", "round"])
        .idx.transform("min")
        .to_numpy()[core()["r"]]
    )
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    fire = np.zeros((len(ids), 10, 2))
    hit = np.full((len(ids), 10, 10), -32)
    future = np.zeros_like(hit, bool)
    delay = np.zeros(len(ids))
    for i in np.unique(u):
        lo, hi = np.searchsorted(log[:, 0], [ids[i], ids[i] + 1])
        _, stamp, a, b, gun, kind, hp = log[lo:hi].T
        dt = stamp - tick[i]
        shot = (gun == 1) & (kind == 2) & (a >= 0) & (dt <= 0) & (dt > -32)
        fire[i, a[shot], (dt[shot] <= -16).astype(int)] = 1
        dam = (gun == 1) & (kind == 0) & (hp > 0) & (a >= 0) & (b >= 0) & (a // 5 != b // 5)
        past = dam & (dt <= 0) & (dt > -32)
        np.maximum.at(hit[i], (a[past], b[past]), dt[past])
        ahead = dam & (dt > 0) & (dt <= 32)
        if ahead.any():
            j = np.flatnonzero(ahead & (dt == dt[ahead].min()))
            if len(j) == 1:
                future[i, a[j[0]], b[j[0]]] = True
                delay[i] = dt[j[0]] / 64
    truth = future[u, s, v]
    assert truth.sum() == future.sum()
    return fire[u, v], hit[u, v, s], truth, delay


def study(
    rows,
    split,
    meta,
    g,
    use,
    u,
    s,
    v,
    now,
    target,
    lead,
    mat,
    total,
    args,
    cache,
    idx,
    h,
    rev,
    potential,
    p,
    roles,
    direct,
    *,
    audit,
):
    w, fold = args[4:6]

    keys, first, k, n = np.unique(10 * u + s, return_index=True, return_inverse=True, return_counts=True)
    t = keys // 10
    assert (np.diff(t) >= 0).all()
    ids, group = np.unique(t, return_inverse=True)
    np.testing.assert_array_equal(ids, idx)
    y = np.bincount(k, target)
    assert y.max() == 1

    def weapon(frame):
        # Zero can indicate a non-gun or missing sample. Clip counts, not magazine fractions.
        a, r, b = frame[u, s, 8:11].T
        return np.c_[a <= 0, a.clip(0, 30) / 30, r, b]

    own = weapon(now)

    if "threat" not in cache:
        cache["threat"] = history(args[19] + 16, u, s, v)
    fire, stamp, hurt, delay = cache["threat"]
    np.testing.assert_array_equal(stamp > -32, mat[:, 15:17].sum(1) > 0)
    line = mat[:, 9] > 0
    multi = np.bincount(k, line)[k] >= 2
    best = np.zeros(len(keys))
    np.maximum.at(best, k, mat[:, 10])
    away = line & (mat[:, 10] < best[k])
    last = np.full(len(keys), -32)
    np.maximum.at(last, k, stamp)
    recent = (stamp > -32) & (stamp == last[k])
    peer = rotate(2 * k + line.astype(int))
    np.testing.assert_array_equal(line, line[peer])
    np.testing.assert_array_equal(k, k[peer])

    def cue(f, r):
        return np.c_[f, f * mat[:, 12], r, r * away, f * away]

    fresh = cue(fire[:, 0], recent)
    wrong = cue(fire[peer, 0], recent[peer])
    bank = dict(
        base=None,
        discharge=fresh[:, :2],
        hit=fresh[:, 2:4],
        full=fresh,
        wrong=wrong,
        older=cue(fire[:, 1], recent),
        cross=np.c_[fresh, fresh[rev]],
    )
    tests = [(i, "base") for i in bank if i != "base"] + [("full", "wrong"), ("full", "older"), ("cross", "full")]
    winners = {"direct": direct}
    for period, event, lag in [("kill", target, lead), ("damage", hurt, delay)]:
        scores = {}
        eligible = use & (total(multi & line & event) > 0)
        for name, f in bank.items():
            x = np.c_[mat, potential, potential[rev], own, own[rev]]
            if f is not None:
                x = np.c_[x, f]
            co = np.vstack([fit(x, event, h, w[j : j + 5, idx], True, pen=30) for j in range(0, len(w), 5)])
            raw = np.exp((x * co[fold[u]]).sum(1))
            prob = raw / (1 + total(raw)[u])
            err = prob - event
            scores[name] = np.c_[
                total(err**2) + total(err) ** 2,
                total(err * away) ** 2,
                total(err * mat[:, 2]) ** 2,
                total(err * mat[:, 3]) ** 2,
            ]
            if period == "kill":
                winners[name] = roles(prob)
            # Diagnostic only, conditional on actual shooter and a screened target.
            choice = raw / np.bincount(k, raw * line)[k].clip(1e-30)
            cond = total(-event.astype(float) * np.log(choice))[eligible]
            off = total(event * away)[eligible]
            peak = np.zeros(len(g))
            np.maximum.at(peak, u, prob)
            pick = np.full(len(g), len(u))
            np.minimum.at(pick, u[prob == peak[u]], np.flatnonzero(prob == peak[u]))
            for cutoff in [0.2, 0.4, 0.6]:
                take = use & (peak >= cutoff)
                ok = take & np.r_[event, False][pick]
                audit.append(
                    dict(
                        split=split,
                        period=period,
                        model=name,
                        threshold=cutoff,
                        reads=use.sum(),
                        events=total(event)[use].sum(),
                        multi=len(cond),
                        off=off.sum(),
                        choice_nll=cond.sum(),
                        calls=take.sum(),
                        correct=ok.sum(),
                        false=(take & ~ok).sum(),
                        expected=peak[take].sum(),
                        quarter=(ok & (lag >= 0.25)).sum(),
                        half=(ok & (lag >= 0.5)).sum(),
                        second=(ok & (lag >= 1)).sum(),
                    )
                )
        compare(rows, meta, g, use, 16, "threat_" + period, split, scores, tests, ["pair", "off", "repeat", "trade"])
    compare(
        rows,
        meta,
        g,
        use,
        16,
        "threat_price",
        split,
        winners,
        tests + [("full", "direct"), ("cross", "direct")],
        ["winner"],
    )
    print(audit[-1], flush=True)


if __name__ == "__main__":
    rows, audit = [], []
    run(partial(wrapper, cache={}, rows=rows, calls=[], extension=partial(study, audit=audit)), motion=True)
    for key, items in [("scores", rows), ("calls", audit)]:
        pd.DataFrame(items).to_csv(OUT / f"worldavengethreat16_{key}.csv", index=False, float_format="%.10f")
