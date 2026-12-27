"""Who hits the first attacker back before the one-second deadline? Development only."""

from functools import partial

import numpy as np
import pandas as pd
from worldbroad16 import OUT, compare, core, development, fit
from worlddamagepath16 import main as run


def targets(tick, u, s, v, first, after_hit=False):
    d = development()[0]
    ids = (
        d.assign(idx=np.arange(len(d)))
        .groupby(["series", "demo", "round"])
        .idx.transform("min")
        .to_numpy()[core()["r"]]
    )
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    who = np.full(len(tick), -1)
    lead = np.zeros(len(tick))
    for e in np.flatnonzero(first):
        k = u[e]
        lo, hi = np.searchsorted(log[:, 0], [ids[k], ids[k] + 1])
        _, stamp, a, b, gun, kind, hp = log[lo:hi].T
        dt = stamp - tick[k]
        hit = (
            (a >= 0)
            & (b >= 0)
            & (a // 5 != b // 5)
            & (dt > 0)
            & (dt <= (128 if after_hit else 64))
            & (gun == 1)
            & (kind == 0)
            & (hp > 0)
        )
        t = dt[hit].min()
        assert t <= 64
        if after_hit:
            hit &= dt <= t + 64
        assert (hit & (dt == t) & (a == s[e]) & (b == v[e])).any()
        later = hit & (dt > t) & (b == s[e]) & (a != v[e])
        if later.any():
            when = dt[later].min()
            helpers = np.unique(a[later & (dt == when)])
            if len(helpers) == 1:
                who[k] = helpers[0]
                lead[k] = when / 64
            else:
                who[k] = -2
    return who, lead


def rotate(group):
    order = np.argsort(group, kind="stable")
    _, start, count = np.unique(group[order], return_index=True, return_counts=True)
    j = np.arange(len(order))
    sw = np.empty_like(j)
    sw[order] = order[j + 1 - np.isin(j, start + count - 1) * np.repeat(count, count)]
    np.testing.assert_array_equal(group, group[sw])
    np.testing.assert_array_equal(np.sort(sw), j)
    return sw


def study(
    rows,
    split,
    meta,
    g,
    use,
    x,
    live,
    u,
    s,
    v,
    actor,
    data,
    index,
    first,
    death,
    sign,
    total,
    fields,
    winner,
    prob,
    conv,
    y,
    wins,
    tick,
    w,
    fold,
    z,
    audit,
    extended=None,
):
    who, lead = targets(tick, u, s, v, first, after_hit=extended is not None)
    slots = np.arange(10)
    e, h = np.nonzero(live[u] & (slots // 5 == v[:, None] // 5) & (slots != v[:, None]))
    k = u[e]
    other = index[k, h, s[e]]
    assert (other >= 0).all()
    truth = first[e] & (h == who[k])
    assert truth.sum() == (who >= 0).sum()
    train = np.flatnonzero(first[e])
    ids, group = np.unique(e[train], return_inverse=True)
    sw = rotate(e)
    wrong = rotate(other)
    assert (h == h[wrong]).all() and (s[e] == s[e[wrong]]).all()

    def pool(a):
        return np.bincount(e, a, minlength=len(u))

    def player(a):
        return np.bincount(k * 10 + h, a, minlength=len(g) * 10).reshape(-1, 10)

    def predict(mat):
        co = fit(mat[train], truth[train], group, w[:, u[ids]], True, pen=30)
        odds = np.exp((mat * co[fold[k]]).sum(1))
        return odds / (1 + pool(odds)[e])

    duel = np.c_[np.ones(len(e)), z[e, 2:7], z[e, 13:]]
    helper = np.c_[duel, z[other, 2:]]
    target = x[k, s[e], :3]
    friend = x[k, h, :3]
    victim = x[k, v[e], :3]
    near = np.exp(-np.linalg.norm(friend - victim, axis=1) / 400)

    def unit(a):
        return a / np.linalg.norm(a, axis=1).clip(1)[:, None]

    angle = 1 - (unit(friend - target) * unit(victim - target)).sum(1)
    geometry = np.c_[near, angle, near * z[other, 13], angle * z[other, 13]]
    cover = predict(np.c_[helper, geometry])
    actual = player(truth)
    scores = {}
    conditional = {}
    risks = {}
    for name, risk in [
        ("duel", predict(duel)),
        ("helper", predict(helper)),
        ("cover", cover),
        ("wrong", predict(np.c_[helper, geometry[wrong]])),
        ("swap", cover[sw]),
    ]:
        assert (pool(risk) <= 1).all()
        risks[name] = risk
        pred = player(risk * prob[e])

        def loss(p):
            err = p - actual
            return np.c_[err.sum(1) ** 2, (err**2).sum(1) + err.sum(1) ** 2]

        scores[name] = loss(pred)
        conditional[name] = loss(player(risk * first[e]))
        for threshold in [0, 0.05, 0.1, 0.2]:
            call = use & (pred.max(1) >= threshold)
            ok = call & (pred.argmax(1) == who)
            audit.append(
                dict(
                    split=split,
                    model=name,
                    threshold=threshold,
                    reads=use.sum(),
                    events=(use & (who >= 0)).sum(),
                    ties=(use & (who == -2)).sum(),
                    swappable_victim=(use[k] & truth & (v[e] != v[e[wrong]])).sum(),
                    calls=call.sum(),
                    correct=ok.sum(),
                    false=(call & ~ok).sum(),
                    expected=pred.max(1)[call].sum(),
                    half=(ok & (lead >= 0.5)).sum(),
                    mass=pred[use].sum(),
                )
            )
    tests = [("helper", "duel"), ("cover", "helper"), ("cover", "wrong"), ("cover", "swap")]
    for scope, sel, losses in [("forecast", use, scores), ("given", use & (total(first) > 0), conditional)]:
        compare(rows, meta, g, sel, 0, scope, split, losses, tests, ["response", "player"])
    if extended is not None:
        extended(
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
            who,
            lead,
            fields,
            winner,
            sign,
            total,
            prob,
            y,
            wins,
            pool,
            truth,
            risks,
        )
    print(audit[-1], flush=True)


if __name__ == "__main__":
    audit = []
    run(partial(study, audit=audit), "worlddamagerescue16", sequence=True, offset=0, at_kill=True)
    pd.DataFrame(audit).to_csv(OUT / "worlddamagerescue16_calls.csv", index=False, float_format="%.10f")
