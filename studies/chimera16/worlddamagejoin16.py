"""Forecast the first additional shooter to damage either duel participant. Development only."""

from functools import partial

import numpy as np
import pandas as pd
from scipy.special import expit
from worldbroad16 import OUT, compare, core, development, fit
from worlddamagecall16 import monitor
from worlddamagepath16 import main as run


def labels(tick, u, s, v, first, offset=16):
    d = development()[0]
    ids = (
        d.assign(idx=np.arange(len(d)))
        .groupby(["series", "demo", "round"])
        .idx.transform("min")
        .to_numpy()[core()["r"]]
    )
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    result = np.zeros((len(u), 10), bool)
    lead = np.zeros(len(u))
    for edge in np.flatnonzero(first):
        k = u[edge]
        lo, hi = np.searchsorted(log[:, 0], [ids[k], ids[k] + 1])
        _, stamp, a, b, gun, kind, hp = log[lo:hi].T
        dt = stamp - tick[k] - offset
        legal = (a >= 0) & (b >= 0) & (a // 5 != b // 5) & (dt > 0) & (dt <= 64) & (gun == 1) & (kind == 0) & (hp > 0)
        t = dt[legal].min()
        assert (legal & (dt == t) & (a == s[edge]) & (b == v[edge])).any()
        later = legal & (dt > t) & (a != s[edge]) & (a != v[edge]) & ((b == s[edge]) | (b == v[edge]))
        if not later.any():
            continue
        pair = np.unique(np.c_[a, b][later & (dt == dt[later].min())], axis=0)
        if len(pair) != 1:
            continue
        result[edge, pair[0, 0]] = True
        lead[edge] = dt[later].min() / 64
    return result, lead


def sequence(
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
    calls,
    rank=None,
    gate=None,
    offset=16,
):
    label, lead = labels(tick, u, s, v, first, offset)
    slots = np.arange(10)[None, :]
    edge, helper = np.nonzero(live[u] & (slots != s[:, None]) & (slots != v[:, None]))
    assert label.sum() == label[edge, helper].sum()
    attack = helper // 5 == s[edge] // 5
    victim = np.where(attack, v[edge], s[edge])
    other = index[u[edge], helper, victim]
    assert (other >= 0).all()
    truth = label[edge, helper]
    role = np.where(attack, 1.0, -1.0)

    def pool(x):
        return np.bincount(edge, x, minlength=len(u))

    def byrole(x):
        return np.c_[np.zeros(len(g)), total(pool(x * attack)), np.zeros(len(g)), total(pool(x * ~attack))]

    actual = byrole(truth)

    def byplayer(x):
        return np.bincount(10 * u[edge] + helper, x, minlength=len(g) * 10).reshape(-1, 10)

    player = byplayer(truth)
    assert (player.sum(1) <= 1).all()
    train = np.flatnonzero(first[edge])
    ids, h = np.unique(edge[train], return_inverse=True)
    base = np.c_[np.ones(len(edge)), role, z[edge, 2:7], z[edge, -4:]]
    detail = z[other, 2:]
    # Rotate within the same role, leaving first pair and role probability fixed.
    group = 2 * edge + attack
    order = np.argsort(group, kind="stable")
    _, start, count = np.unique(group[order], return_index=True, return_counts=True)
    sw = np.empty(len(edge), int)
    sw[order] = order[
        np.arange(len(order)) + 1 - np.isin(np.arange(len(order)), start + count - 1) * np.repeat(count, count)
    ]
    np.testing.assert_array_equal(group, group[sw])
    np.testing.assert_array_equal(np.sort(sw), np.arange(len(sw)))
    observed = np.c_[total(sign * first), total(sign * death), total(sign * pool(truth * role))]
    coef = winner(np.c_[fields, observed])
    raw = (fields * coef[:, :-3]).sum(1)
    quiet = expit(raw)
    score = raw[u] + sign * coef[u, -3]

    def branch(f):
        value = score + f * sign * coef[u, -2]
        return expit(value), expit(value[edge] + sign[edge] * role * coef[u[edge], -1]) - expit(value[edge])

    a, da = branch(0)
    b, db = branch(1)
    null = quiet + total(prob * ((1 - conv) * a + conv * b - quiet[u]))
    wins["off"] = ((null - y) ** 2)[:, None]
    losses = {}
    conditional = {}

    def assess(name, pred):
        assert (pool(pred) <= 1).all()

        def loss(x):
            err = byplayer(x) - player
            return np.c_[err.sum(1) ** 2, (err**2).sum(1) + err.sum(1) ** 2]

        joint = pred * prob[edge]
        losses[name] = loss(joint)
        conditional[name] = loss(pred * first[edge])
        win = null + total(prob * ((1 - conv) * pool(pred * da) + conv * pool(pred * db)))
        assert ((win >= 0) & (win <= 1)).all()
        wins[name] = ((win - y) ** 2)[:, None]
        call = []
        monitor(split, "pooled", meta, g, use, tick, byrole(joint), actual, total(lead), [], call)
        for item in call:
            item["model"] = name
        calls.extend(call)
        audit.append(
            dict(
                split=split,
                model=name,
                reads=use.sum(),
                assist=actual[use, 1].sum(),
                rescue=actual[use, 3].sum(),
                expected=total(pool(joint))[use].sum(),
                swappable=(use[u[edge]] & truth & (sw != np.arange(len(sw)))).sum(),
            )
        )

    for name, mat in [("duel", base), ("aim", np.c_[base, detail[:, :-4]]), ("helper", np.c_[base, detail])]:
        co = fit(mat[train], truth[train], h, w[:, u[ids]], True, pen=30)
        odds = np.exp((mat * co[fold[u[edge]]]).sum(1))
        risk = odds / (1 + pool(odds)[edge])
        assess(name, risk)
    assess("rotated", risk[sw])
    if gate is not None:
        gate(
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
        )
    if rank is not None:
        rank(
            rows,
            split,
            meta,
            g,
            use,
            u,
            edge,
            group,
            helper,
            truth,
            lead,
            prob,
            risk,
            sw,
            other,
            z,
            byplayer,
            player,
            train,
            h,
            w[:, u[ids]],
            fold,
            tick,
            w,
            first,
        )
    tests = [("helper", k) for k in ["duel", "aim", "rotated"]]
    for name, sel, loss in [("forecast", use, losses), ("given", use & (total(first) > 0), conditional)]:
        compare(rows, meta, g, sel, offset, name, split, loss, tests, ["intervene", "player"])
    compare(
        rows,
        meta,
        g,
        use,
        offset,
        "round",
        split,
        wins,
        tests + [("helper", k) for k in ["direct", "flash", "off"]],
        ["winner"],
    )
    print(audit[-1], flush=True)


if __name__ == "__main__":
    audit = []
    calls = []
    run(partial(sequence, audit=audit, calls=calls), "worlddamagejoin16", sequence=True)
    for key, data in [("events", audit), ("calls", calls)]:
        pd.DataFrame(data).to_csv(OUT / f"worlddamagejoin16_{key}.csv", index=False, float_format="%.10f")
