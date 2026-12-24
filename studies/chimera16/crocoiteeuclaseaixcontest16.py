"""Predict the earliest qualifying pair or no event per separated wound episode."""

from functools import partial

import numpy as np
import pandas as pd
from crocoiteeuclaseaixepisode16 import episodes, review
from crocoiteeuclaseaixwarning16 import OUT, audit, compare, detail, main
from crocoiteeuclasecalicofit16 import fit


def contest(rows, alerts, d, k, lag, r, t, u, v, first, lead, y, pred, x, tr, te):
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
    common = np.zeros((len(groups), design.shape[1]))
    np.add.at(common, h, design)
    common /= count[:, None]
    rates = dict(
        race=predict(design),
        pool=predict(common[h]),
        state=predict(design[:, :-1]),
        size=predict(np.c_[design, np.log(count[h])]),
    )
    for tag in ("uniform", "aim", "root"):
        p = pred[tag][order].clip(1e-8, 1 - 1e-7)
        rates[tag] = p / (1 - p)
    vals = {}
    ranked = {}
    for tag, raw in rates.items():
        denom = 1 + np.bincount(h, raw)
        null = 1 / denom
        p = raw / denom[h]
        np.testing.assert_allclose(np.bincount(h, p) + null, 1)
        vals[tag] = np.c_[np.bincount(h, (p - target) ** 2) + (null - (1 - event)) ** 2, (1 - null - event) ** 2]
        ranked[tag] = np.zeros(len(y))
        ranked[tag][order] = p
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
            [("race", a) for a in ("pool", "state", "uniform", "aim", "root")] + [("size", "race")],
            ["joint", "event"],
        )
    review(alerts, d, k, lag, r, t, u, v, first, lead, answer, ranked)
    print(k, lag, len(groups), event.sum(), sum(y[order]), flush=True)


if __name__ == "__main__":
    rows = []
    alerts = []
    main(partial(audit, detail=partial(detail, competition=partial(contest, rows, alerts))))
    for name, records in [("contest", rows), ("contestrates", alerts)]:
        pd.DataFrame(records).to_csv(OUT / ("crocoiteeuclaseaix" + name + ".csv"), index=False, float_format="%.10f")
