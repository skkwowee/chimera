"""Teammate coverage and fresh gunfire after a kill. Development only."""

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

    before, after = cache["inputs"][-2:]
    np.testing.assert_allclose(after["flash"], mat[:, 9:13])
    initial, prior = before["flash"][:, :2].T
    clear, focus = mat[:, 9:11].T

    def ally(x):
        return np.bincount(key, x)[key] - x

    def both(x):
        return np.c_[x, x[rev]]

    count = ally(np.ones(len(u)))
    np.testing.assert_array_equal(count, n[k[rev]] - 1)
    opened = clear * (1 - initial)
    gain = (focus - prior).clip(0)
    structure = both(np.c_[count, count == 0, ally(clear), ally(focus)])
    change = both(np.c_[ally(opened), ally(gain)])

    def support(f):
        return both(np.c_[ally(f * clear), ally(f * focus)])

    prev = old[rev]
    shot = fresh[rev]
    # Preserve team, focal kill role and prior firing status in the live shuffle.
    swap = rotate(4 * key + 2 * mat[:, 2].astype(int) + prev.astype(int))
    wrong = shot[swap]
    np.testing.assert_array_equal(wrong, wrong[rotate(10 * u + s)])
    np.testing.assert_array_equal(ally(wrong) + wrong, ally(shot) + shot)
    start = shot * (1 - prev)
    fake = wrong * (1 - prev)
    control = np.c_[structure, change, support(prev)]
    design = dict(
        base=None,
        allies=structure,
        move=np.c_[structure, change],
        prior=control,
        fire=np.c_[control, support(shot)],
        start=np.c_[control, support(start)],
        swapped=np.c_[control, support(fake)],
        opening=np.c_[control, both(np.c_[ally(start * opened), ally(start * gain)])],
        unseen=np.c_[control, both(ally(start * (1 - clear)))],
    )
    tests = [(i, "base") for i in design if i != "base"] + [
        ("move", "allies"),
        ("start", "prior"),
        ("start", "swapped"),
        ("start", "fire"),
        ("opening", "prior"),
        ("unseen", "prior"),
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

    fixed = np.c_[weapon_summary, summary(old)]

    # Count ordered pairs with the second teammate flagged. Halve the symmetric unflagged total.
    def overlap(f):
        return np.c_[total(sign * clear * ally(f * clear)), total(sign * focus * ally(f * focus))]

    common = np.c_[fixed, overlap(np.ones(len(u))) / 2, overlap(prev)]
    for name, z, forecast in [
        ("prior", common, "prior"),
        ("new", np.c_[common, overlap(start)], "start"),
        ("wrong", np.c_[common, overlap(fake)], "swapped"),
    ]:
        d, model = match(z)
        winners[name + "Direct"] = d
        winners[name + "Role"] = model(bank[forecast])
        if name == "new":
            winners["newBase"] = model(bank["base"])
            winners["newPrior"] = model(bank["prior"])
    tests_win = [
        ("priorDirect", "direct"),
        ("priorRole", "priorDirect"),
        ("priorRole", "direct"),
        ("newDirect", "priorDirect"),
        ("newDirect", "wrongDirect"),
        ("newRole", "newDirect"),
        ("newRole", "priorRole"),
        ("newRole", "wrongRole"),
        ("newRole", "newBase"),
        ("newRole", "newPrior"),
        ("start", "direct"),
    ]

    def reads(x):
        return ((total(x) > 0) & use).sum()

    change_count = reads((start != fake) * clear)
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
                    changed=change_count,
                    started=reads(start),
                    clear_start=reads(start * clear),
                    opened=reads(start * opened),
                    overlap=reads(start * clear * ally(clear)),
                    calls=take.sum(),
                    correct=ok.sum(),
                    false=(take & ~ok).sum(),
                    expected=peak[take].sum(),
                    half=(ok & (lead >= 0.5)).sum(),
                    second=(ok & (lead >= 1)).sum(),
                )
            )
    compare(rows, meta, g, use, 16, "supportfire", split, scores, tests, ["pair", "shooter", "repeat", "trade"])
    compare(rows, meta, g, use, 16, "supportfire_price", split, winners, tests + tests_win, ["winner"])
    print(audit[-1], flush=True)


if __name__ == "__main__":
    rows, audit = [], []
    run(partial(wrapper, cache={}, rows=rows, calls=[], extension=partial(study, audit=audit)), motion=True)
    for key, items in [("scores", rows), ("calls", audit)]:
        pd.DataFrame(items).to_csv(OUT / f"worldavengesupportfire16_{key}.csv", index=False, float_format="%.10f")
