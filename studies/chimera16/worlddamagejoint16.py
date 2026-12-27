"""Joint teammate retaliation and victim death in the second after first damage. Development only."""

from functools import partial

import numpy as np
import pandas as pd
from scipy.special import expit
from worlddamagerescue16 import OUT, compare, core, development, fit, run, study


def outcomes(tick, u, s, v, first, who, lead):
    d = development()[0]
    ids = (
        d.assign(idx=np.arange(len(d)))
        .groupby(["series", "demo", "round"])
        .idx.transform("min")
        .to_numpy()[core()["r"]]
    )
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    dead = np.zeros(len(u), bool)
    lethal = np.zeros_like(dead)
    trade = np.zeros_like(dead)
    for e in np.flatnonzero(first):
        k = u[e]
        lo, hi = np.searchsorted(log[:, 0], [ids[k], ids[k] + 1])
        _, stamp, a, b, gun, kind, hp = log[lo:hi].T
        dt = stamp - tick[k]
        t = dt[(dt > 0) & (gun == 1) & (kind == 0) & (hp > 0) & (a == s[e]) & (b == v[e])].min()
        assert t <= 64
        death = (kind == 1) & (dt >= t) & (dt <= t + 64)
        down = death & (b == v[e])
        dead[e] = down.any()
        if who[k] >= 0:
            kill = death & (gun == 1) & (a == who[k]) & (b == s[e]) & (dt >= 64 * lead[k])
            lethal[e] = kill.any()
            trade[e] = lethal[e] and (down & (a == s[e]) & (dt < dt[kill].min())).any()
    return dead, lethal, trade


def joint(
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
    w,
    fold,
    z,
    counts,
):
    dead, lethal, trade = outcomes(tick, u, s, v, first, who, lead)
    reply = pool(truth) > 0
    assert (lethal <= reply).all() and (trade <= dead).all()
    mat = np.c_[np.ones(len(u)), z[:, 2:7], z[:, 13:]]

    def conditional(sel, target, flag):
        ids = np.flatnonzero(sel)
        co = fit(np.c_[mat[ids], flag[ids]], target[ids], np.arange(len(ids)), w[:, u[ids]], True, pen=30)[fold[u]]
        raw = (mat * co[:, :-1]).sum(1)
        return expit(raw), expit(raw + co[:, -1])

    d0, d1 = conditional(first, dead, reply)
    k0, k1 = conditional(reply, lethal, dead)

    # Within each victim state, columns mean no response, nonfatal response, lethal response.
    def distribution(r):
        return np.c_[
            (1 - r) * (1 - d0), r * (1 - d1) * (1 - k0), r * (1 - d1) * k0, (1 - r) * d0, r * d1 * (1 - k1), r * d1 * k1
        ]

    p = distribution(pool(risks["helper"]))
    independent = (p.reshape(-1, 2, 3).sum(2)[:, :, None] * p.reshape(-1, 2, 3).sum(1)[:, None, :]).reshape(-1, 6)
    obs = np.eye(6)[dead * 3 + reply.astype(int) + lethal] * first[:, None]
    select = use[u] & first
    counts.append(
        dict(
            split=split,
            hits=select.sum(),
            dead=dead[select].sum(),
            reply=reply[select].sum(),
            lethal=lethal[select].sum(),
            both=(dead & lethal & select).sum(),
            ordered_trade=trade[select].sum(),
            pred_dead=total(prob * p[:, 3:].sum(1))[use].sum(),
            pred_lethal=total(prob * (p[:, 2] + p[:, 5]))[use].sum(),
            pred_both=total(prob * p[:, 5])[use].sum(),
        )
    )
    print(counts[-1], flush=True)
    flags = np.array([[1, d, int(r > 0), int(r == 2)] for d in range(2) for r in range(3)])
    labels = np.column_stack([total(sign * val) for val in (obs @ flags).T])

    def price(cols):
        co = winner(np.c_[fields, labels[:, cols]])
        n = len(cols)
        raw = (fields * co[:, :-n]).sum(1)
        value = expit(raw[u, None] + sign[:, None] * (co[u, -n:] @ flags[:, cols].T))

        def loss(q):
            pred = expit(raw) + total(prob * ((q * value).sum(1) - expit(raw[u])))
            assert ((pred >= 0) & (pred <= 1)).all()
            return ((pred - y) ** 2)[:, None]

        return loss

    full = price([0, 1, 2, 3])
    scores = dict(
        direct=wins["direct"],
        first=price([0])(p),
        death=price([0, 1])(p),
        response=price([0, 2])(p),
        noKill=price([0, 1, 2])(p),
    )
    events = {}
    for name, q in [("joint", p), ("independent", independent), ("duel", distribution(pool(risks["duel"])))]:
        np.testing.assert_allclose(q.sum(1), 1)
        assert (q >= 0).all()
        scores[name] = full(q)
        events[name] = np.column_stack(
            [
                total((q - obs) ** 2 @ np.ones(6) * first),
                sum(total(prob * a - b) ** 2 for a, b in zip(q.T, obs.T)) + (total(prob) - total(first)) ** 2,
            ]
        )
    compare(
        rows, meta, g, use, 0, "joint", split, scores, [("joint", key) for key in scores if key != "joint"], ["winner"]
    )
    for j, key in enumerate(["given", "forecast"]):
        compare(
            rows,
            meta,
            g,
            use & (total(first) > 0) if j == 0 else use,
            0,
            "outcome_" + key,
            split,
            {k: a[:, j : j + 1] for k, a in events.items()},
            [("joint", "independent"), ("joint", "duel")],
            ["states"],
        )


def experiment(*args, counts, **kwargs):
    callback = partial(joint, counts=counts, **{key: kwargs[key] for key in ("w", "fold", "z")})
    study(*args, **kwargs, audit=[], extended=callback)


if __name__ == "__main__":
    counts = []
    run(partial(experiment, counts=counts), "worlddamagejoint16", sequence=True, offset=0, at_kill=True)
    pd.DataFrame(counts).to_csv(OUT / "worlddamagejoint16_counts.csv", index=False, float_format="%.10f")
