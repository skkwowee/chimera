"""Hold event probability fixed and test conditional ranking at three issue times."""

from functools import partial

import numpy as np
import pandas as pd
from crocoiteeuclaseaixepisode16 import episodes, review
from crocoiteeuclaseaixwarning16 import OUT, audit, compare, detail, main
from crocoiteeuclasecalicofit16 import fit


def contest(rows, alerts, stats, d, k, lag, r, t, u, v, first, lead, y, pred, x, tr, te):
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
    race = predict(design)
    race /= 1 + np.bincount(h, race)[h]
    mass = np.bincount(h, race)
    weights = w * event
    weights *= 500 / weights.sum(1, keepdims=True)

    def rank(features, labels=target):
        coef = fit(features, labels, h, weights, False)
        scores = np.exp((features * coef[te[order]]).sum(1))
        return scores / np.bincount(h, scores)[h]

    start = count.cumsum() - count
    offset = np.arange(len(h)) - start[h]
    rotated = start[h] + (offset + 1) % count[h]
    features = design[:, 1:]
    rng = np.random.default_rng(84)
    shuffle = start[h] + (offset + rng.integers(1, np.maximum(count, 2))[h]) % count[h]
    np.testing.assert_array_equal(np.bincount(h, target[shuffle]), event)
    ranks = dict(
        race=race / mass[h],
        hybrid=rank(features),
        state=rank(features[:, :-1]),
        shuffle=rank(features, target[shuffle]),
        flat=1 / count[h],
    )
    ranks["rotate"] = ranks["hybrid"][rotated]
    vals = {}
    ranked = {}
    for tag, q in ranks.items():
        p = q * mass[h]
        np.testing.assert_allclose(np.bincount(h, p), mass)
        vals[tag] = np.c_[np.bincount(h, (p - target) ** 2) + (mass - event) ** 2]
        ranked[tag] = np.zeros(len(y))
        ranked[tag][order] = p
        ids = np.array([a[np.argmax(ranked[tag][a])] for a in groups])
        for scope, mask in dict(all=ix >= 0, first=first[ix]).items():
            use = mask & (count > 1) & (event > 0)
            stats.append(
                dict(
                    lag=lag,
                    split=k[:-1],
                    model=tag,
                    scope=scope,
                    episodes=mask.sum(),
                    predicted=mass[mask].mean(),
                    observed=event[mask].mean(),
                    multiple=use.sum(),
                    correct=answer[ids[use]].sum(),
                    chance=(1 / count[use]).sum(),
                    confidence=(ranked[tag][ids[use]] / mass[use]).mean(),
                )
            )
    # Expected loss after uniformly permuting scores inside each episode.
    p = ranks["hybrid"] * mass[h]
    vals["expected"] = np.c_[np.bincount(h, p * p) + event - 2 * event * mass / count + (mass - event) ** 2]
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
            [("hybrid", tag) for tag in vals if tag != "hybrid"],
            ["joint"],
        )
    ranked["aim"] = ranked["race"]
    review(alerts, d, k, lag, r, t, u, v, first, lead, answer, ranked)


if __name__ == "__main__":
    rows = []
    alerts = []
    stats = []
    main(partial(audit, detail=partial(detail, competition=partial(contest, rows, alerts, stats))))
    for name, records in [("stable", rows), ("stablerates", alerts), ("stablecal", stats)]:
        df = pd.DataFrame(records)
        if name == "stablerates":
            df = df[df.model != "aim"].rename(columns={"vs_aim": "vs_race"})
        df.to_csv(OUT / ("crocoiteeuclaseaix" + name + ".csv"), index=False, float_format="%.10f")
