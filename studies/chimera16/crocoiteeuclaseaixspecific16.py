"""Test helper-specific alignment against same-time team and wounded-player controls."""

from functools import partial

import numpy as np
import pandas as pd
from competition16 import degrees
from crocoiteeuclaseaixfreeze16 import experiment
from crocoiteeuclaseaixwarning16 import OUT, audit, detail, main


def features(team, v, u, w):
    ix = np.arange(len(u))
    assert (u != w).all() and (u // 5 == w // 5).all()
    now = team[:, -1]
    live = (team[:, :, :, 0] > 0).all(1)
    slots = np.arange(10)

    def nearest(s):
        ok = live & (slots != s[:, None]) & (slots // 5 == s[:, None] // 5)
        dist = np.linalg.norm(now[:, :, 2:5] - now[ix, s, None, 2:5], axis=2)
        return np.where(ok.any(1), np.where(ok, dist, np.inf).argmin(1), s)

    donor = nearest(v)
    alt = nearest(u)
    current = now[ix, v, 5:7]
    last = team[ix, 0, v, 5:7]
    change = (now[ix, donor, 5:7] - team[ix, 0, donor, 5:7] + 180) % 360 - 180
    wrong = last + change * (donor != v)[:, None]
    wrong[:, 1] = wrong[:, 1].clip(-89, 89)

    def align(target, angle):
        f = now[ix[:, None], np.c_[v, target]]
        p = np.zeros((len(u), 2, 14), "f")
        p[:, :, :5] = f[:, :, 2:7]
        p[:, :, 11] = f[:, :, 7]
        p[:, 0, 3:5] = angle
        return np.exp(-degrees(p)[:, 0, 1] / 12)

    return dict(
        current=align(u, current),
        last=align(u, last),
        wrong=align(u, wrong),
        wound=align(w, current) * live[ix, w],
        alive=live[ix, w],
        alt=align(alt, current) * (alt != u),
        other=alt != u,
        donor=donor != v,
    )


def variants(initial, now, raw, order):
    f = {k: v[order] for k, v in raw.items()}
    np.testing.assert_allclose(now[:, 7], f["current"])
    print("pairs, donor, alternate, wounded alive", len(order), f["donor"].sum(), f["other"].sum(), f["alive"].sum())
    context = np.c_[now[:, :7], f["wound"], f["alive"], f["alt"], f["other"], f["donor"]]
    designs = dict(
        frozen=initial,
        current=now,
        held=np.c_[now[:, :7], f["last"]],
        swap=np.c_[now[:, :7], f["wrong"]],
        context=context,
        adjusted=np.c_[context, f["current"]],
        prior=np.c_[context, f["last"]],
        wrong=np.c_[context, f["wrong"]],
        wound=np.c_[now, f["wound"], f["alive"]],
    )
    pairs = [
        ("current", "held"),
        ("current", "swap"),
        ("adjusted", "context"),
        ("adjusted", "prior"),
        ("adjusted", "wrong"),
        ("adjusted", "current"),
        ("wound", "current"),
    ]
    return designs, pairs


if __name__ == "__main__":
    rows, rates = [], []
    callback = partial(experiment, {}, rows, rates, variants=variants)
    main(partial(audit, detail=partial(detail, competition=callback, team_features=features)))
    for name, data in [("specific", rows), ("specificrates", rates)]:
        pd.DataFrame(data).rename(columns={"vs_aim": "vs_frozen"}).to_csv(
            OUT / ("crocoiteeuclaseaix" + name + ".csv"), index=False, float_format="%.10f"
        )
