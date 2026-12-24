"""Separate episode occurrence and conditional source ranking at +16 ticks."""

from functools import partial

import numpy as np
import pandas as pd
from crocoiteeuclaseaixepisode16 import episodes, review
from crocoiteeuclaseaixfit16 import fit as binary
from crocoiteeuclaseaixwarning16 import OUT, audit, compare, detail, main
from crocoiteeuclasecalicofit16 import fit
from fuseclock16 import rounds
from rippleflash16 import ROOT, clock


def context(d, r, t):
    flags = np.zeros((len(t), 2, 4))
    for rid, start, _, frames, e in rounds(d):
        ix = np.flatnonzero(r == rid)
        q = t[ix] - start
        before = frames[q, :, 0]
        after = frames[q + 16, :, 0]
        signals = e[q[:, None] + np.arange(1, 17)]
        for side in (0, 1):
            sl = slice(side * 5, side * 5 + 5)
            flags[ix, side] = np.c_[
                (after[:, sl] > 0).sum(1),
                (before[:, sl] - after[:, sl]).clip(0).sum(1) / 100,
                signals[:, :, sl, 4].any(1).sum(1),
                signals[:, :, sl, 6].any(1).sum(1),
            ]
    archive = np.vstack([np.load(ROOT / f"{s}_{m}.npy") for s, m in d.groupby(["series", "demo"]).indices])
    duration, age, _, _ = clock(dict(r=r, tick=t + 17), archive, 0)
    flash = (duration - age / 64).clip(0, 1).reshape(-1, 2, 5).sum(2)
    return np.c_[flags.reshape(len(t), -1), flash]


def contest(rows, alerts, cache, d, k, lag, r, t, u, v, first, lead, y, pred, x, tr, te):
    if lag != 16:
        return
    groups = episodes(r, t, u, v)
    order = np.concatenate(groups)
    ix = np.array([a[0] for a in groups])
    count = np.array(list(map(len, groups)))
    h = np.repeat(np.arange(len(groups)), count)
    assert (te[ix[h]] == te[order]).all()
    answer = np.zeros_like(y)
    for a in groups:
        if y[a].any():
            chosen = a[np.argmin(np.where(y[a], lead[a], 9999))]
            answer[chosen] = True
    target = answer[order]
    event = np.bincount(h, target)
    assert event.max() == 1
    w = tr[:, ix].astype(float)
    w *= 500 / w.sum(1, keepdims=True)

    def predict(design):
        coef = fit(design, target, h, w, True)
        return np.exp((design * coef[te[order]]).sum(1))

    design = np.c_[np.ones(len(h)), x[order]]
    if not cache:
        cache.append((r[ix], t[ix], context(d, r[ix], t[ix])))
    np.testing.assert_array_equal(cache[0][0], r[ix])
    np.testing.assert_array_equal(cache[0][1], t[ix])
    ctx = cache[0][2]
    aimed = np.array([x[g, -1].max() for g in groups])
    gap = np.array([x[g, 3].min() for g in groups])
    state = np.c_[np.log(count), gap, aimed, x[ix, 0]]

    def gate(features):
        return binary(features, event, tr[:, ix].astype("f"), te[ix]).astype(float)

    base = gate(state)
    team = gate(np.c_[state, ctx[:, :8]])
    utility = gate(np.c_[state, ctx])
    # Condition the ranker on positive episodes only, retaining one joint forecast for every read.
    weights = w * event
    weights *= 500 / weights.sum(1, keepdims=True)
    coef = fit(design[:, 1:], target, h, weights, False)
    score = np.exp((design[:, 1:] * coef[te[order]]).sum(1))
    rank = score / np.bincount(h, score)[h]
    race = predict(design)
    race /= 1 + np.bincount(h, race)[h]
    q = pred["uniform"][order].astype(float).clip(1e-7, 1 - 1e-7)
    odds = q / (1 - q)
    uniform = odds / (1 + np.bincount(h, odds)[h])
    models = dict(
        race=race,
        uniform=uniform,
        gate=base[h] * rank,
        team=team[h] * rank,
        utility=utility[h] * rank,
        flat=base[h] / count[h],
        hybrid=np.bincount(h, race)[h] * rank,
    )
    vals = {}
    ranked = {}
    for name, p in models.items():
        mass = np.bincount(h, p)
        assert (mass <= 1.000001).all()
        vals[name] = np.c_[np.bincount(h, (p - target) ** 2) + (mass - event) ** 2, (mass - event) ** 2]
        ranked[name] = np.zeros(len(y))
        ranked[name][order] = p
    for scope, mask in dict(all=ix >= 0, first=first[ix]).items():
        compare(
            rows,
            d,
            r[ix],
            mask,
            lag,
            scope,
            k[:-1],
            vals,
            [
                ("gate", "race"),
                ("gate", "uniform"),
                ("gate", "flat"),
                ("team", "gate"),
                ("utility", "team"),
                ("hybrid", "race"),
                ("gate", "hybrid"),
            ],
            ["joint", "event"],
        )
    ranked["aim"] = ranked["race"]
    review(alerts, d, k, lag, r, t, u, v, first, lead, answer, ranked)


if __name__ == "__main__":
    rows = []
    alerts = []
    main(partial(audit, detail=partial(detail, competition=partial(contest, rows, alerts, []))))
    for name, records in [("gate", rows), ("gaterates", alerts)]:
        df = pd.DataFrame(records)
        if name == "gaterates":
            df = df[df.model != "aim"].rename(columns={"vs_aim": "vs_race"})
        df.to_csv(OUT / ("crocoiteeuclaseaix" + name + ".csv"), index=False, float_format="%.10f")
