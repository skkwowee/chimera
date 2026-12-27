"""Separate intervention, side and identity errors and score helpers directly. Development only."""

from functools import partial

import numpy as np
import pandas as pd
from worlddamagejoin16 import OUT, compare, fit, run, sequence


def direct(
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
    weights,
    fold,
    tick,
    w,
    first,
    audit,
):
    r = u[edge]
    keys, inv = np.unique(10 * r + helper, return_inverse=True)
    k = keys // 10
    ids, slot = np.unique(k, return_inverse=True)
    assert not w[fold[ids[use[ids]]], ids[use[ids]]].any()
    target = player[k, keys % 10]
    assert target.sum() == truth.sum()

    def peak(f):
        out = np.full(len(keys), -np.inf)
        np.maximum.at(out, inv, f)
        return out

    def mean(f):
        return np.bincount(inv, f) / np.bincount(inv)

    def fit_direct(mat):
        co = fit(mat, target, slot, w[:, ids], True, pen=30)
        odds = np.exp((mat * co[fold[k]]).sum(1))
        pred = np.zeros_like(player)
        pred[k, keys % 10] = odds / (1 + np.bincount(k, odds)[k])
        return pred

    near, aim, line, aligned = z[other][:, [6, 13, 15, 16]].T
    access = z[edge, 15]
    enemy = z[edge, 17]
    basic = np.c_[
        np.ones(len(k)),
        mean(z[other, 2]),
        peak(near),
        peak(aim),
        peak(line),
        peak(aligned),
        mean(near),
        mean(aim),
        np.log(np.bincount(inv)),
    ]
    # Match the helper's target to the relevant participant's bearing.
    shared = np.where(group % 2 == 1, access, enemy)
    features = np.c_[
        basic,
        peak(near * shared),
        peak(aim * shared),
        peak(line * shared),
        peak(aligned * shared),
        peak(z[other, 17]),
        peak(z[other, 18]),
    ]
    base = byplayer(prob[edge] * risk)
    known = byplayer(first[edge] * risk)
    actual = player.sum(1) > 0
    who = player.argmax(1)
    latency = np.bincount(r, truth * lead[edge], minlength=len(g))

    def calls(pred):
        cand = np.flatnonzero(use & (pred.sum(1) >= 0.1))
        cand = cand[np.argsort(tick[cand], kind="stable")]
        _, i = np.unique(g[cand], return_index=True)
        return cand[i]

    reference = calls(base)
    losses = {}

    def assess(name, pred):
        err = pred - player
        assert (pred.sum(1) <= 1 + 1e-9).all()
        losses[name] = np.c_[err.sum(1) ** 2, (err**2).sum(1) + err.sum(1) ** 2]
        choice = pred.argmax(1)
        same = choice // 5 == who // 5
        exact = choice == who
        side_known = np.where(np.arange(10)[None, :] // 5 == who[:, None] // 5, pred, -1).argmax(1)
        for key, sel in [("fixed", reference), ("own", calls(pred)), ("events", np.flatnonzero(use & actual))]:
            ok = sel[actual[sel]]
            audit.append(
                dict(
                    split=split,
                    model=name,
                    sample=key,
                    calls=len(sel),
                    no_event=len(sel) - len(ok),
                    wrong_team=(~same[ok]).sum(),
                    wrong_player=(same[ok] & ~exact[ok]).sum(),
                    exact=exact[ok].sum(),
                    half=(exact[ok] & (latency[ok] >= 0.5)).sum(),
                    given_team=(side_known[ok] == who[ok]).sum(),
                    given_pair=(known[ok].argmax(1) == who[ok]).sum(),
                    expected=pred[sel].max(1).sum(),
                )
            )

    raw = fit_direct(basic)
    rich = fit_direct(features)
    assess("path", base)
    assess("direct", raw)
    assess("shared", rich)
    assess("blend", (base + rich) / 2)
    compare(
        rows,
        meta,
        g,
        use,
        16,
        "helper_direct",
        split,
        losses,
        [(k, "path") for k in ["direct", "shared", "blend"]],
        ["event", "identity"],
    )
    print(split, audit[-12], flush=True)


if __name__ == "__main__":
    audit = []
    run(partial(sequence, audit=[], calls=[], rank=partial(direct, audit=audit)), "worlddamagedirect16", sequence=True)
    pd.DataFrame(audit).to_csv(OUT / "worlddamagedirect16_errors.csv", index=False, float_format="%.10f")
