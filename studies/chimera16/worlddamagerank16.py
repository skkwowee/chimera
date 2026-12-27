"""Test helper identity with fixed first-pair and role probabilities. Development only."""

from functools import partial

import numpy as np
import pandas as pd
from worlddamagejoin16 import OUT, compare, fit, run, sequence


def rank(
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
    first_hit,
    audit,
):
    r = u[edge]

    def pool(x):
        return np.bincount(group, x)[group]

    count = pool(np.ones(len(edge)))
    mass = pool(risk)
    assert (mass > 0).all()
    selected = truth & use[r] & (count > 1)
    ids = np.flatnonzero(selected)
    assert len(np.unique(r[ids])) == len(ids)
    assert z.shape[1] == 19
    near = z[other, 6]
    aim = z[other, 13]
    old = z[other, 11]

    def learned(mat):
        co = fit(mat[train], truth[train], h, weights, True, pen=30)
        return np.exp((mat * co[fold[r]]).sum(1))

    basic = np.c_[np.ones(len(edge)), near, aim]
    base = byplayer(risk * prob[edge])
    event = base.sum(1)
    seq = np.flatnonzero(use & (event >= 0.1))
    seq = seq[np.argsort(tick[seq], kind="stable")]
    _, first = np.unique(g[seq], return_index=True)
    take = seq[first]
    latency = np.bincount(r, truth * lead[edge], minlength=len(g))
    losses = {}

    def assess(name, score):
        share = score / pool(score)
        pred = byplayer(prob[edge] * mass * share)
        np.testing.assert_allclose(pred.sum(1), event, atol=1e-8)
        losses[name] = ((pred - player) ** 2).sum(1)[:, None]
        peak = np.full(group.max() + 1, -np.inf)
        np.maximum.at(peak, group, score)
        top = score == peak[group]
        credit = top / pool(top)
        likely = pred.argmax(1)
        correct = player[take, likely[take]] > 0
        audit.append(
            dict(
                split=split,
                model=name,
                choices=len(ids),
                top=credit[ids].sum(),
                chance=(1 / count[ids]).sum(),
                late=(latency[r[ids]] >= 0.5).sum(),
                late_top=credit[ids][latency[r[ids]] >= 0.5].sum(),
                calls=len(take),
                events=player[take].sum(),
                exact=correct.sum(),
                half=(correct & (latency[take] >= 0.5)).sum(),
                expected=pred[take].max(1).sum(),
            )
        )

    assess("helper", risk)
    assess("swap", risk[sw])
    assess("distance", near)
    assess("aim", aim)
    assess("old", old)
    assess("simple", learned(basic))
    assess("screen", learned(np.c_[basic, z[other, 15:17]]))
    assess("uniform", np.ones(len(edge)))
    compare(
        rows,
        meta,
        g,
        use,
        16,
        "rank",
        split,
        losses,
        [("helper", name) for name in losses if name != "helper"],
        ["player_only"],
    )
    print(split, audit[-8], flush=True)


if __name__ == "__main__":
    audit = []
    run(partial(sequence, audit=[], calls=[], rank=partial(rank, audit=audit)), "worlddamagerank16", sequence=True)
    pd.DataFrame(audit).to_csv(OUT / "worlddamagerank16_rank.csv", index=False, float_format="%.10f")
