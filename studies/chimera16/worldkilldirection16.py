"""Separate next-kill side, victim activity and current team state. Development only."""

from functools import partial

import numpy as np
from scipy.special import expit
from worldkillvalue16 import build, main, prepare, select, trigger


def setup(features, context, new, killer, shots, u, i, j):
    bank, base, tests, _, _ = build(features, context, new, killer, shots, u, i, j)
    live = new[:, :, 5] > 0
    fired = (shots[:, :, 2:].sum(2) > 0) * live
    prior = (shots[:, :, :2].sum(2) > 0) * live
    values = [("direct", "plain"), ("direct", "nofire"), ("onlyfire", "plain"), ("rich", "direct"), ("half", "direct")]
    values.extend([("side", k) for k in ("direct", "half", "neutral", "reverse", "frozenodds", "event", "signed")])
    values.extend([("individual", k) for k in ("side", "mean", "balanced", "pooled", "direct")])
    values.extend(
        [
            ("mean", "side"),
            ("balanced", "side"),
            ("signed", "direct"),
            ("signed", "neutralSign"),
            ("actor", "side"),
            ("roleSign", "side"),
            ("individual", "roleSign"),
            ("balanced", "roleSign"),
            ("mean", "roleSign"),
        ]
    )
    return bank, base, tests, values, partial(integrate, context, live, fired, prior, killer, shots)


def integrate(
    context, live, fired, prior, killer, shots, model, base, y, u, k, i, j, masks, label, predictions, *, partition=None
):
    n = len(k)
    side = np.arange(10) // 5
    own = side == k[:, None] // 5
    direction = 2 * own.astype(float) - 1
    sign = direction[u, i]
    assert (sign == -direction[u, j]).all()
    np.testing.assert_array_equal(base[:, -2], (direction * fired).sum(1))

    def direct(x):
        return expit((x * model(x, y)).sum(1))

    totals = np.c_[
        (direction * prior).sum(1),
        (direction * live * shots[:, :, 2:].sum(2)).sum(1),
        (direction * killer * fired).sum(1),
    ]
    result = dict(
        plain=direct(context),
        nofire=direct(base[:, np.arange(base.shape[1]) != base.shape[1] - 2]),
        onlyfire=direct(np.c_[context, base[:, -2]]),
        rich=direct(np.c_[base, totals]),
    )
    prob = predictions["half"]
    mass = np.bincount(u, weights=prob)
    group = u * 2 + side[i]
    byside = np.bincount(group, weights=prob, minlength=2 * n)
    count = np.bincount(group, minlength=2 * n)
    assert (count > 0).all()
    uniform = byside[group] / count[group]
    neutral = mass[u] / (2 * count[group])
    reverse = byside[group ^ 1] / count[group]
    frozen = predictions["frozen"]
    odds = np.bincount(group, weights=frozen)[group] / np.bincount(u, weights=frozen)[u]
    fixed = mass[u] * odds / count[group]
    for weights in (uniform, neutral, reverse, fixed):
        np.testing.assert_allclose(np.bincount(u, weights=weights), mass, atol=1e-10)

    def price(key, edges, controls=None):
        obs = np.zeros((n, edges.shape[1]))
        np.add.at(obs, u, label[:, None] * edges)
        co = model(np.c_[base, obs], y)
        raw = (base * co[:, : base.shape[1]]).sum(1)
        value = expit(raw[u] + (co[u, base.shape[1] :] * edges).sum(1))
        for name, p in {key: prob, **(controls or {})}.items():
            estimate = (1 - mass) * expit(raw) + np.bincount(u, weights=p * value)
            assert ((estimate >= 0) & (estimate <= 1)).all()
            result[name] = estimate

    s = sign[:, None]
    role = np.c_[masks, sign]
    price("signed", s, {"neutralSign": neutral})
    price("event", np.ones_like(s))
    # Distribute each role's original mass across its members, keeping role and side intact.
    rolekey = u * 4 + masks.argmax(1)
    pooled = np.bincount(rolekey, weights=prob)[rolekey] / np.bincount(rolekey)[rolekey]
    np.testing.assert_allclose(np.bincount(group, weights=pooled), byside)
    price(
        "side",
        np.c_[np.ones(len(u)), sign],
        {"neutral": neutral, "reverse": reverse, "frozenodds": fixed, "sidecheck": uniform},
    )
    np.testing.assert_allclose(result["sidecheck"], result["side"])
    price("roleSign", role)
    rate = fired.reshape(n, 2, 5).sum(2) / live.reshape(n, 2, 5).sum(2)
    mean = rate[u, side[j]]
    price("mean", np.c_[role, sign * mean])
    price("balanced", np.c_[role, sign * (fired[u, j] - mean)])
    price("individual", np.c_[role, sign * fired[u, j]], {"pooled": pooled})
    price("actor", np.c_[role, sign * fired[u, i]])
    return result


if __name__ == "__main__":
    main(
        partial(
            trigger,
            landmark=partial(select, extension=partial(prepare, extension=setup), with_middle=True, with_past=True),
            output="worldkilldirection16",
        ),
        edges=True,
    )
