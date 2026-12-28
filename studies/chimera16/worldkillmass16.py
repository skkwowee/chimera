"""Separate event probability from conditional kill side in round value. Development only."""

from functools import partial

import numpy as np
import pandas as pd
from history16 import OUT
from scipy.special import expit
from worldkillvalue16 import build, main, prepare, select, trigger


def setup(features, context, new, killer, shots, u, i, j, *, records):
    bank, base, tests, _, _ = build(features, context, new, killer, shots, u, i, j)
    fired = shots[:, :, 2:].sum(2) > 0
    alive = new[:, :, 5] > 0
    prefix = np.zeros((len(new), 2))
    prefix[u] = bank["half"][:, 1:3]
    np.testing.assert_array_equal(prefix[u], bank["half"][:, 1:3])
    # Trigger allegiance and remaining time in 32-tick bins.
    strata = 4 * prefix[:, 0].astype(int) + ((prefix[:, 1] * 128 - 1) // 32).astype(int)
    assert ((strata >= 0) & (strata < 8)).all()
    values = [
        ("current", k)
        for k in (
            "direct",
            "half",
            "fixed",
            "clock",
            "mass",
            "odds",
            "paststate",
            "oldmass",
            "oldodds",
            "flat",
            "flatmass",
            "flatodds",
        )
    ]
    values.extend([("victim", k) for k in ("direct", "current", "pooled", "centered", "actor", "priorVictim")])
    values.extend(
        [("clock", "direct"), ("odds", "clock"), ("mass", "clock"), ("centered", "current"), ("pooled", "current")]
    )
    return bank, base, tests, values, partial(integrate, records, strata, alive, fired, shots[:, :, :2].sum(2) > 0)


def integrate(
    records, strata, alive, fired, prior, model, base, y, u, k, i, j, masks, label, predictions, *, partition
):
    train, fold, use, split = partition
    n = len(k)
    group = 2 * u + (i // 5 == k[u] // 5).astype(int)
    sign = 2 * (group % 2) - 1

    def sums(x):
        return np.bincount(group, weights=x, minlength=2 * n).reshape(n, 2)

    truth = sums(label)
    event = truth.sum(1)
    assert (event <= 1).all() and not train[fold[use], np.flatnonzero(use)].any()

    def decompose(x):
        freq = sums(x)
        total = freq.sum(1)
        assert ((total > 0) & (total < 1)).all()
        return total, freq[:, 1] / total

    m, s = decompose(predictions["half"])
    fm, fs = decompose(predictions["frozen"])
    # Counts for each prediction include only the corresponding training rows.
    weights = train[fold].astype(float)
    pm = (weights @ event + 1) / (weights.sum(1) + 2)
    ps = (weights @ truth[:, 1] + 1) / (weights @ event + 2)
    local = weights * (strata[:, None] == strata[None, :])
    cm = (local @ event + 10 * pm) / (local.sum(1) + 10)
    cs = (local @ truth[:, 1] + 10 * ps) / (local @ event + 10)

    def fit_head(edges):
        observed = np.zeros((n, edges.shape[1]))
        np.add.at(observed, u, label[:, None] * edges)
        co = model(np.c_[base, observed], y)
        raw = (base * co[:, : base.shape[1]]).sum(1)
        return raw, co[:, base.shape[1] :]

    common = np.c_[np.ones(len(u)), sign]
    raw, coef = fit_head(common)
    branches = expit(np.c_[raw, raw + coef[:, 0] - coef[:, 1], raw + coef[:, 0] + coef[:, 1]])
    result = {}
    outcome = np.c_[1 - event, truth]
    for name, rate, side in [
        ("current", m, s),
        ("clock", cm, cs),
        ("mass", m, cs),
        ("odds", cm, s),
        ("paststate", fm, fs),
        ("oldmass", fm, s),
        ("oldodds", m, fs),
        ("flat", pm, ps),
        ("flatmass", pm, s),
        ("flatodds", m, ps),
        ("fixed", m, np.full(n, 0.5)),
    ]:
        p = np.c_[1 - rate, rate * (1 - side), rate * side]
        np.testing.assert_allclose(p.sum(1), 1)
        assert (p > 0).all()
        result[name] = (p * branches).sum(1)
        ok = use & (event > 0)
        records.append(
            dict(
                split=split,
                design=name,
                reads=use.sum(),
                events=ok.sum(),
                expected=rate[use].sum(),
                event_brier=np.mean((rate[use] - event[use]) ** 2),
                side_brier=np.mean((side[ok] - truth[ok, 1]) ** 2),
                logloss=-np.mean((outcome[use] * np.log(p[use])).sum(1)),
            )
        )

    def price(name, trait, p=None):
        if p is None:
            p = predictions["half"]
        z = np.c_[common, trait * sign]
        raw, coef = fit_head(z)
        value = expit(raw[u] + (z * coef[u]).sum(1))
        np.testing.assert_allclose(sums(p), sums(predictions["half"]))
        result[name] = (1 - m) * expit(raw) + np.bincount(u, weights=p * value)

    pool = sums(predictions["half"]).ravel()[group] / np.bincount(group)[group]
    avg = (fired & alive).reshape(n, 2, 5).sum(2) / alive.reshape(n, 2, 5).sum(2)
    price("victim", fired[u, j])
    price("pooled", fired[u, j], pool)
    price("centered", fired[u, j] - avg[u, j // 5])
    price("actor", fired[u, i])
    price("priorVictim", prior[u, j])
    return result


if __name__ == "__main__":
    records = []
    main(
        partial(
            trigger,
            landmark=partial(
                select,
                extension=partial(prepare, extension=partial(setup, records=records)),
                with_middle=True,
                with_past=True,
            ),
            output="worldkillmass16",
        ),
        edges=True,
    )
    pd.DataFrame(records).to_csv(OUT / "worldkillmass16_components.csv", index=False, float_format="%.10f")
