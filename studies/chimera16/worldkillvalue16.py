"""Integrate support-conditioned victim value over forecast next kills. Development only."""

from functools import partial

import numpy as np
from scipy.special import expit
from worldkillbraced16 import main, prepare, select, trigger


def build(features, context, new, killer, shots, u, i, j):
    bank = {k: features[k] for k in ("refresh", "updated", "frozen", "change", "history", "firing", "half")}
    live = new[:, :, 5] > 0
    n = len(new)
    team = np.arange(10) // 5
    near = (team[:, None] == team) & ~np.eye(10, dtype=bool) & live[:, :, None] & live[:, None, :]
    dist = np.linalg.norm(new[:, :, None, :3] - new[:, None, :, :3], axis=3)
    support = (near * np.exp(-dist / 500)).max(2)
    hp = new[:, :, 5] / 100
    fired = (shots[:, :, 2:].sum(2) > 0).astype(float)
    traits = np.stack([hp, support, fired, hp * support], 2) * live[:, :, None]
    # Winner is the opening killer's side. Column one says if the trigger killer is on it.
    opener = np.where(bank["half"][:, 1] > 0, killer.argmax(1)[u] // 5, 1 - killer.argmax(1)[u] // 5)
    owner = np.zeros(n, int)
    owner[u] = opener
    assert (owner[u] == opener).all()
    sign = np.where(team == owner[:, None], 1.0, -1.0)
    balance = (traits * sign[:, :, None]).sum(1)
    bank["near"] = np.c_[bank["half"], support[u, i], support[u, j]]
    tests = [("near", "half"), ("half", "change"), ("half", "firing")]
    values = (
        [("half", "direct"), ("direct", "plain"), ("rolecheck", "half"), ("near", "half")]
        + [
            ("value", key)
            for key in (
                "direct",
                "half",
                "health",
                "support",
                "activity",
                "additive",
                "wrong",
                "pooled",
                "distance",
                "unsigned",
            )
        ]
        + [("support", "half"), ("health", "half"), ("additive", "half")]
    )
    print(
        "survivors, nearest teammate beyond 500, injured and beyond 500",
        live.sum(),
        (live & (support < np.exp(-1))).sum(),
        (live & (support < np.exp(-1)) & (hp < 1)).sum(),
        flush=True,
    )
    return bank, np.c_[context, balance], tests, values, partial(integrate, traits, owner, context)


def integrate(traits, owner, context, model, base, y, u, k, i, j, masks, label, predictions, *, partition=None):
    np.testing.assert_array_equal(k // 5, owner)
    n = len(base)
    sign = np.where(i // 5 == owner[u], 1.0, -1.0)
    probs = predictions["half"]
    none = 1 - np.bincount(u, weights=probs)
    assert (none >= 0).all()
    # Preserve probability mass in each role but discard within-role identity.
    group = 4 * u + masks.argmax(1)
    pooled = np.bincount(group, weights=probs)[group] / np.bincount(group)[group]
    np.testing.assert_allclose(np.bincount(group, weights=probs), np.bincount(group, weights=pooled))

    def average(edge, prob=probs):
        # Realized transitions enter the training design only. Evaluate all
        # legal hypothetical outcomes plus the no-qualifying-kill outcome.
        obs = np.zeros((n, edge.shape[1]))
        np.add.at(obs, u, label[:, None] * edge)
        co = model(np.c_[base, obs], y)
        raw = (base * co[:, : base.shape[1]]).sum(1)
        conditional = expit(raw[u] + (edge * co[u, base.shape[1] :]).sum(1))
        residual = 1 - np.bincount(u, weights=prob)
        assert (residual >= -1e-10).all()
        out = residual * expit(raw) + np.bincount(u, weights=prob * conditional)
        assert ((out >= 0) & (out <= 1)).all()
        return out

    x = traits[u, j] * sign[:, None]
    # Circular victim permutation within each read and role. A trade
    # necessarily fixes the victim, so that group remains unchanged.
    ids = np.unique(group * 10 + j)
    nextid = np.roll(ids, -1)
    first = np.minimum.reduceat(ids, np.flatnonzero(np.r_[True, np.diff(ids // 10) != 0]))
    key = ids // 10
    nxt = np.where(nextid // 10 == key, nextid, first[np.searchsorted(first // 10, key)])
    np.testing.assert_array_equal(np.sort(nxt), ids)
    assert ((nxt != ids) | (np.bincount(key)[key] == 1)).all()
    alt = nxt[np.searchsorted(ids, group * 10 + j)] % 10
    assert (j // 5 == alt // 5).all() and (alt[masks[:, 1]] == j[masks[:, 1]]).all()
    wrong = traits[u, alt] * sign[:, None]
    full = np.c_[masks, x]
    result = dict(
        plain=expit((context * model(context, y)).sum(1)),
        rolecheck=average(masks),
        value=average(full),
        pooled=average(full, pooled),
        distance=average(full, predictions["near"]),
        wrong=average(np.c_[masks, wrong]),
        unsigned=average(np.c_[masks, traits[u, j]]),
        additive=average(np.c_[masks, x[:, :3]]),
    )
    for col, name in enumerate(("health", "support", "activity")):
        result[name] = average(np.c_[masks, x[:, col]])
    return result


if __name__ == "__main__":
    main(
        partial(
            trigger,
            landmark=partial(select, extension=partial(prepare, extension=build), with_middle=True, with_past=True),
            output="worldkillvalue16",
        ),
        edges=True,
    )
