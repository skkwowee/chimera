"""Forecast repeated damage or a response from the victim or a teammate. Development only."""

from functools import partial

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from scipy.special import expit, softmax
from worldbroad16 import OUT, compare, core, development, fit
from worlddamagepath16 import main as run


def labels(tick, u, s, v, first, immediate=None, lead=None):
    d = development()[0]
    ids = (
        d.assign(idx=np.arange(len(d)))
        .groupby(["series", "demo", "round"])
        .idx.transform("min")
        .to_numpy()[core()["r"]]
    )
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    result = np.zeros((len(u), 4), bool)
    for edge in np.flatnonzero(first):
        k = u[edge]
        lo, hi = np.searchsorted(log[:, 0], [ids[k], ids[k] + 1])
        _, stamp, a, b, gun, kind, hp = log[lo:hi].T
        dt = stamp - tick[k] - 16
        legal = (a >= 0) & (b >= 0) & (a // 5 != b // 5) & (dt > 0) & (dt <= 64) & (gun == 1) & (kind == 0) & (hp > 0)
        t = dt[legal].min()
        if immediate is not None:
            immediate[edge] = (
                (dt == t) & (kind == 1) & (gun == 1) & (a >= 0) & (a // 5 != b // 5) & (b == v[edge])
            ).any()
        assert (legal & (dt == t) & (a == s[edge]) & (b == v[edge])).any()
        later = legal & (dt > t)
        if not later.any():
            continue
        pair = np.unique(np.c_[a, b][later & (dt == dt[later].min())], axis=0)
        if len(pair) != 1:
            continue
        i, j = pair[0]
        if lead is not None:
            lead[edge] = dt[later].min() / 64
        if j == v[edge]:
            result[edge, int(i != s[edge])] = True
        elif j == s[edge]:
            result[edge, 2 + int(i != v[edge])] = True
    return result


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
    extension=None,
    monitor=None,
    min_lead=0,
):
    immediate = np.zeros_like(first)
    lead = np.zeros(len(u))
    label = labels(tick, u, s, v, first, immediate, lead)
    label[lead < min_lead] = False
    obs = np.flatnonzero(first)
    direction = np.array([1, 1, -1, -1])

    def aggregate(m):
        return np.column_stack([total(col) for col in m.T])

    truth = aggregate(label)
    assert (truth.sum(1) <= 1).all()
    observed = np.c_[total(sign * first), total(sign * death), aggregate(label * sign[:, None] * direction)]
    coef = winner(np.c_[fields, observed])
    raw = (fields * coef[:, :-6]).sum(1)
    event = raw[u] + sign * coef[u, -6]
    shift = sign[:, None] * direction * coef[u, -4:]

    def value(f):
        base = event + f * sign * coef[u, -5]
        return expit(base[:, None] + shift) - expit(base[:, None])

    null = expit(raw)
    prior = null + total(prob * ((1 - conv) * expit(event) + conv * expit(event + sign * coef[u, -5]) - null[u]))
    wins["noFollow"] = ((prior - y) ** 2)[:, None]
    rev = index[u, v, s]

    def support(f):
        key = u * 10 + v
        return np.bincount(key, f)[key] - f

    line, aim = data["flash"][:, :2].T
    other = np.c_[support(line), support(aim)]
    peer = rotate(live)
    swap = index[u, peer[u, s], peer[u, v]]
    np.testing.assert_array_equal(np.sort(swap), np.arange(len(u)))
    scores = {}
    cond = {}

    def model(name, feat):
        # Joint factorization by eventual victim death. Both branches are integrated at prediction.
        eye = np.eye(4)

        def mat(f, i):
            block = np.c_[np.ones(len(i)), f, feat[i]]
            return (block[:, None, None, :] * eye[None, :, :, None]).reshape(len(i) * 4, -1)

        co = fit(
            mat(death[obs], obs), label[obs].ravel(), np.repeat(np.arange(len(obs)), 4), w[:, u[obs]], True, pen=30
        )

        def predict(f):
            block = np.c_[np.ones(len(u)), np.full(len(u), f), feat]
            logits = np.einsum("ij,ikj->ik", block, co[fold[u]].reshape(len(u), 4, -1))
            return softmax(np.c_[logits, np.zeros(len(u))], axis=1)[:, :4]

        def score(key, a, b):
            joint = a * (1 - conv[:, None]) + b * conv[:, None]
            pred = aggregate(prob[:, None] * joint)
            if monitor is not None:
                monitor(split, key, meta, g, use, tick, pred, truth, total(lead))
            assert (pred.sum(1) <= total(prob) + 1e-8).all()

            def loss(p):
                e = p - truth
                return np.c_[(e**2).sum(1) + e.sum(1) ** 2, e[:, 2:].sum(1) ** 2, e[:, [1, 3]].sum(1) ** 2]

            scores[key] = loss(pred)
            cond[key] = loss(aggregate(first[:, None] * joint))
            win = prior + total(prob * ((1 - conv) * (a * value(0)).sum(1) + conv * (b * value(1)).sum(1)))
            assert ((win >= 0) & (win <= 1)).all()
            wins[key] = ((win - y) ** 2)[:, None]
            for k, role in enumerate(["repeat", "assist", "return", "rescue"]):
                audit.append(
                    dict(
                        split=split,
                        model=key,
                        role=role,
                        reads=use.sum(),
                        events=truth[use, k].sum(),
                        expected=pred[use, k].sum(),
                    )
                )

        a, b = predict(0), predict(1)
        score(name, a, b)
        if name == "team":
            score("swapBoth", a[swap], b[swap])
        return score

    model("prior", np.zeros((len(u), 0)))
    model("duel", z[:, [2, 3, 4, 5, 6, -4, -3, -2, -1]])
    score_fn = model("team", np.c_[z[:, [2, 3, 4, 5, 6, -4, -3, -2, -1]], other, other[rev]])
    tests = [("team", k) for k in ["prior", "duel", "swapBoth"]]
    if extension is not None:
        tests = extension(
            split,
            u,
            obs,
            w,
            fold,
            z,
            other,
            rev,
            death,
            immediate,
            label,
            swap,
            scores,
            cond,
            wins,
            use,
            audit,
            score_fn,
        )
    for key, scope, sel in [(scores, "sequence", use), (cond, "given", use & (total(first) > 0))]:
        compare(rows, meta, g, sel, 16, scope, split, key, tests, ["next", "return", "teammate"])
    compare(
        rows,
        meta,
        g,
        use,
        16,
        "value",
        split,
        wins,
        tests + [("team", k) for k in ["direct", "flash", "noFollow"]],
        ["winner"],
    )
    print(split, truth[use].sum(0), flush=True)


if __name__ == "__main__":
    audit = []
    run(partial(sequence, audit=audit), "worlddamageseq16", sequence=True)
    pd.DataFrame(audit).to_csv(OUT / "worlddamageseq16_roles.csv", index=False, float_format="%.10f")
