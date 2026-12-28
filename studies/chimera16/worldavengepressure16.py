"""Team pressure versus candidate discharge in next-kill forecasts. Development only."""

from functools import partial

import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from worldavengeallpair16 import OUT, compare, fit, rotate, run, wrapper
from worldavengethreat16 import history


def study(
    rows,
    split,
    meta,
    g,
    use,
    u,
    s,
    v,
    now,
    target,
    lead,
    mat,
    total,
    args,
    cache,
    idx,
    h,
    rev,
    potential,
    p,
    roles,
    direct,
    *,
    audit,
):
    w, fold = args[4:6]

    keys, first, k, n = np.unique(10 * u + s, return_index=True, return_inverse=True, return_counts=True)
    t = keys // 10
    assert (np.diff(t) >= 0).all()
    ids, group = np.unique(t, return_inverse=True)
    np.testing.assert_array_equal(ids, idx)
    y = np.bincount(k, target)
    assert y.max() == 1

    def weapon(frame):
        # Zero can indicate a non-gun or missing sample. Clip counts, not magazine fractions.
        a, r, b = frame[u, s, 8:11].T
        return np.c_[a <= 0, a.clip(0, 30) / 30, r, b]

    own = weapon(now)

    if "fire" not in cache:
        cache["fire"] = history(args[19] + 16, u, s, v)[0]
    fresh, old = cache["fire"].T
    line, aim = mat[:, 11:13].T
    # Candidate victim's fire is shared across the shooters facing that player.
    key = 10 * u + v
    np.testing.assert_array_equal(fresh, fresh[rotate(key)])
    peer = rotate(2 * (10 * u + s) + mat[:, 3].astype(int))
    np.testing.assert_array_equal(fresh[peer], fresh[peer][rotate(key)])
    exact = rotate(8 * (10 * u + s) + 4 * mat[:, 3].astype(int) + 2 * (line > 0) + (mat[:, 9] > 0))

    def pool(x):
        return np.bincount(10 * u + s, x)[10 * u + s]

    def pressure(f):
        return np.c_[pool(f), pool(f * line), pool(f * aim), f[rev]]

    def candidate(f):
        return np.c_[f, f * aim]

    current = pressure(fresh)
    np.testing.assert_array_equal(current[:, 0], pool(fresh[peer]))
    np.testing.assert_array_equal(pool(fresh * line), pool(fresh[exact] * line))
    design = dict(
        base=None,
        fire=candidate(fresh),
        prior=candidate(old),
        swap=candidate(fresh[peer]),
        team=current,
        full=np.c_[current, candidate(fresh)],
        wrong=np.c_[current, candidate(fresh[peer])],
        restricted=np.c_[current, candidate(fresh[exact])],
        priorTeam=np.c_[current, candidate(fresh), pressure(old), candidate(old)],
    )
    tests = [(i, "base") for i in design if i != "base"] + [
        ("fire", "prior"),
        ("fire", "swap"),
        ("full", "team"),
        ("full", "wrong"),
        ("full", "restricted"),
        ("priorTeam", "full"),
    ]
    x, reg, price, role, value, loss = cache["current_price"]
    sign = mat[:, 1]
    weapon_summary = np.column_stack([total(sign * a * b) for a in own.T for b in (1 / n[k], mat[:, 10])])

    def summary(f):
        return np.column_stack([total(-sign * f * b) for b in (1 / n[k[rev]], line, aim)])

    np.testing.assert_allclose(summary(fresh)[:, 0], summary(fresh[peer])[:, 0], atol=1e-9)

    def match(z):
        xx = np.c_[x, z]
        pen = torch.cat([reg, reg.new_full((z.shape[1],), 30)])
        return loss(expit((xx * value(xx, pen=pen)).sum(1))), price(role, x=xx, reg=pen)

    winners = {"direct": direct}
    bank = {}
    scores = {}
    for name, f in design.items():
        features = np.c_[mat, potential, potential[rev], own, own[rev]]
        if f is not None:
            features = np.c_[features, f]
        co = np.vstack([fit(features, target, h, w[j : j + 5, idx], True, pen=30) for j in range(0, len(w), 5)])
        raw = np.exp((features * co[fold[u]]).sum(1))
        bank[name] = raw / (1 + total(raw)[u])
    for name, z, forecast in [
        ("weapon", weapon_summary, "base"),
        ("current", np.c_[weapon_summary, summary(fresh)], "full"),
        ("old", np.c_[weapon_summary, summary(old)], "prior"),
        ("rotated", np.c_[weapon_summary, summary(fresh[peer])], "swap"),
    ]:
        d, model = match(z)
        winners[name + "Direct"] = d
        winners[name + "Role"] = model(bank[forecast])
        if name == "current":
            winners["currentBase"] = model(bank["base"])
            winners["currentFire"] = model(bank["fire"])
            winners["currentTeam"] = model(bank["team"])
    tests_win = (
        [("currentDirect", i + "Direct") for i in ["weapon", "old", "rotated"]]
        + [("currentRole", i) for i in ["currentDirect", "currentBase", "currentTeam", "weaponRole", "rotatedRole"]]
        + [
            ("currentFire", "currentDirect"),
            ("currentFire", "currentBase"),
            ("currentFire", "currentRole"),
            ("fire", "direct"),
        ]
    )
    changed = (total(fresh != fresh[peer]) > 0) & use
    restricted = (total(fresh != fresh[exact]) > 0) & use
    for name, prob in bank.items():
        assert (total(prob) < 1).all() and (prob > 0).all()
        err = prob - target
        sm = np.bincount(k, prob)
        null = total(err) ** 2
        scores[name] = np.c_[
            total(err**2) + null,
            np.bincount(t, (sm - y) ** 2, minlength=len(g)) + null,
            total(err * mat[:, 2]) ** 2,
            total(err * mat[:, 3]) ** 2,
        ]
        winners[name] = roles(prob)
        peak = np.zeros(len(g))
        np.maximum.at(peak, u, prob)
        pick = np.full(len(g), len(u))
        np.minimum.at(pick, u[prob == peak[u]], np.flatnonzero(prob == peak[u]))
        for cutoff in [0.2, 0.4, 0.6]:
            take = use & (peak >= cutoff)
            ok = take & np.r_[target, False][pick]
            audit.append(
                dict(
                    split=split,
                    model=name,
                    threshold=cutoff,
                    reads=use.sum(),
                    changed=changed.sum(),
                    restricted=restricted.sum(),
                    calls=take.sum(),
                    correct=ok.sum(),
                    false=(take & ~ok).sum(),
                    expected=peak[take].sum(),
                    half=(ok & (lead >= 0.5)).sum(),
                    second=(ok & (lead >= 1)).sum(),
                )
            )
    compare(rows, meta, g, use, 16, "pressure", split, scores, tests, ["pair", "shooter", "repeat", "trade"])
    compare(rows, meta, g, use, 16, "pressure_price", split, winners, tests + tests_win, ["winner"])
    print(audit[-1], flush=True)


if __name__ == "__main__":
    rows, audit = [], []
    run(partial(wrapper, cache={}, rows=rows, calls=[], extension=partial(study, audit=audit)), motion=True)
    for key, items in [("scores", rows), ("calls", audit)]:
        pd.DataFrame(items).to_csv(OUT / f"worldavengepressure16_{key}.csv", index=False, float_format="%.10f")
