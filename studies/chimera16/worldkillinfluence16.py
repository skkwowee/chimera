"""Does victim activity help beyond role and current-state summaries? Development only."""

from functools import partial

import numpy as np
import pandas as pd
from history16 import OUT
from scipy.special import expit
from worldkillvalue16 import build, main, prepare, select, trigger


def wrap(d, mid, log, old, new, delay, r, q, tick, *args, past, records, audit=None):
    series = d.iloc[r].series.to_numpy()
    return prepare(
        d,
        mid,
        log,
        old,
        new,
        delay,
        r,
        q,
        tick,
        *args,
        past=past,
        extension=partial(setup, series, records, audit=audit),
    )


def setup(series, records, features, context, new, killer, shots, u, i, j, *, audit=None):
    bank, base, tests, _, _ = build(features, context, new, killer, shots, u, i, j)
    live = new[:, :, 5] > 0
    fired = live & (shots[:, :, 2:].sum(2) > 0)
    # Observer-independent features available at the forecast tick, before the next casualty.
    strength = np.stack(
        [
            killer * fired,
            live * shots[:, :, 2:].sum(2),
            live * (shots[:, :, :2].sum(2) > 0),
            fired * new[:, :, 5] / 100,
            fired * (new[:, :, 8] <= 5),
            fired * new[:, :, 11],
            fired * (new[:, :, 9] > 0),
        ],
        2,
    )
    values = [
        ("victim", key) for key in ("direct", "side", "roles", "swap", "pooled", "rolemean", "killeronly", "others")
    ]
    values.extend([("rich", key) for key in ("state", "richside", "richroles", "richswap", "victim", "richother")])
    values.extend(
        [("state", "direct"), ("richside", "side"), ("roles", "pooled"), ("others", "side"), ("killeronly", "side")]
    )
    return bank, base, tests, values, partial(integrate, series, records, fired, strength, killer, live, audit=audit)


def integrate(
    series,
    records,
    fired,
    strength,
    killer,
    live,
    model,
    base,
    y,
    u,
    k,
    i,
    j,
    masks,
    label,
    predictions,
    *,
    partition,
    audit=None,
):
    train, fold, use, split = partition
    n = len(k)
    assert not train[fold[use], np.flatnonzero(use)].any()
    sign = np.where(i // 5 == k[u] // 5, 1.0, -1.0)
    direction = np.where(np.arange(10) // 5 == k[:, None] // 5, 1.0, -1.0)
    np.testing.assert_array_equal(base[:, -2], (direction * fired).sum(1))
    rich = np.c_[base, (direction[:, :, None] * strength).sum(1)]
    p = predictions["half"]
    none = 1 - np.bincount(u, weights=p)
    role = 4 * u + masks.argmax(1)
    team = 2 * u + i // 5

    def uniform(group):
        return np.bincount(group, weights=p)[group] / np.bincount(group)[group]

    pool = uniform(team)
    roles = uniform(role)
    # Within each role rotate victim weights, preserving the attacker as well.
    key = (role * 10 + i) * 10 + j
    order = np.argsort(key)
    assert len(np.unique(key)) == len(key)
    groups = key[order] // 10
    first = np.flatnonzero(np.r_[True, np.diff(groups) != 0])
    start = np.repeat(first, np.diff(np.r_[first, len(order)]))
    dest = np.where(np.r_[np.diff(groups) == 0, False], np.arange(len(order)) + 1, start)
    alt = np.empty_like(order)
    alt[order] = order[dest]
    np.testing.assert_array_equal(np.sort(alt), np.arange(len(u)))
    assert (i == i[alt]).all() and (role == role[alt]).all()
    assert ((j != j[alt]) | masks[:, 1]).all()
    for weights in (roles, p[alt]):
        np.testing.assert_allclose(np.bincount(role, weights=weights), np.bincount(role, weights=p), atol=1e-10)
    for weights in (roles, p[alt], pool):
        np.testing.assert_allclose(np.bincount(team, weights=weights), np.bincount(team, weights=p), atol=1e-10)
    common = np.c_[np.ones(len(u)), sign]

    def direct(x):
        return expit((x * model(x, y)).sum(1))

    result = dict(state=direct(rich))

    branches = {}

    def fit(x, name, trait=None, controls=None):
        z = common if trait is None else np.c_[common, trait * sign]
        obs = np.zeros((n, z.shape[1]))
        np.add.at(obs, u, label[:, None] * z)
        co = model(np.c_[x, obs], y)
        raw = (x * co[:, : x.shape[1]]).sum(1)
        branch = expit(raw[u] + (z * co[u, x.shape[1] :]).sum(1))
        if name in ("victim", "rich"):
            branches[name] = (none * expit(raw), branch)
        for key, w in {name: p, **(controls or {})}.items():
            result[key] = none * expit(raw) + np.bincount(u, weights=w * branch)

    active = fired[u, j]
    other = active & ~killer[u, j]
    fit(base, "side")
    fit(base, "victim", active, dict(roles=roles, swap=p[alt], pooled=pool))
    fit(base, "rolemean", np.bincount(role, weights=active)[role] / np.bincount(role)[role])
    fit(base, "killeronly", active & killer[u, j])
    fit(base, "others", other)
    fit(rich, "richside")
    fit(rich, "rich", active, dict(richroles=roles, richswap=p[alt]))
    fit(rich, "richother", other)
    # Omit one held-out series from the paired score, without retraining.
    truth = (y > 0.5).astype(float)
    _, g = np.unique(series[use], return_inverse=True)
    counts = np.bincount(g)
    for left, controls in [
        ("victim", ["direct", "side", "roles", "swap", "pooled"]),
        ("rich", ["state", "richside", "richroles", "richswap"]),
    ]:
        for right in controls:
            baseline = direct(base) if right == "direct" else result[right]
            diff = ((result[left] - truth) ** 2 - (baseline - truth) ** 2)[use]
            total = np.bincount(g, weights=diff)
            omit = (diff.sum() - total) / (len(g) - counts)
            records.append(
                dict(
                    split=split,
                    design=left + "_vs_" + right,
                    series=len(counts),
                    difference=diff.mean(),
                    equal_series=(total / counts).mean(),
                    favorable=(total < 0).sum(),
                    omit_min=omit.min(),
                    omit_max=omit.max(),
                    reversals=(omit * diff.mean() < 0).sum(),
                )
            )
    if audit is not None:
        audit(split, use, truth, role, i, j, p, active, result, branches)
    return result


if __name__ == "__main__":
    records = []
    main(
        partial(
            trigger,
            landmark=partial(select, extension=partial(wrap, records=records), with_middle=True, with_past=True),
            output="worldkillinfluence16",
        ),
        edges=True,
    )
    pd.DataFrame(records).to_csv(OUT / "worldkillinfluence16_influence.csv", index=False, float_format="%.10f")
