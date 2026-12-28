"""Concentration versus independent coverage with fixed shooter margins. Development only."""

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

    def avg(x):
        return np.bincount(k, x)[k] / n[k]

    uniform = avg(clear)
    diffuse = avg(focus)
    visible = clear * diffuse / uniform.clip(1e-12)
    for raw, mean in [(clear, uniform), (focus, diffuse), (focus, visible)]:
        np.testing.assert_allclose(avg(raw), avg(mean), atol=1e-10)
    common = both(np.c_[count, count == 0])

    def context(c, f):
        return both(np.c_[ally(c), ally(f), ally(prev * c), ally(prev * f)])

    expected = context(uniform, diffuse)
    observed = context(clear, focus)
    # Keep exact original ordering for the prior study replication.
    control = np.c_[structure, change, support(prev)]
    design = dict(
        base=None,
        prior=control,
        size=common,
        margin=np.c_[common, expected],
        actual=np.c_[common, observed],
        equal=np.c_[common, context(clear, visible)],
        residual=np.c_[common, expected, observed - expected],
        health=np.c_[common, observed, both(ally(focus) * mat[:, 5])],
    )
    tests = [(i, "base") for i in design if i != "base"] + [
        ("actual", "margin"),
        ("actual", "equal"),
        ("residual", "margin"),
        ("health", "actual"),
        ("choice", "margin"),
        ("who", "margin"),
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

    def mass(name):
        return np.bincount(k, bank[name])[k]

    bank["choice"] = bank["actual"] * mass("margin") / mass("actual")
    bank["who"] = bank["margin"] * mass("actual") / mass("margin")
    np.testing.assert_allclose(mass("choice"), mass("margin"))
    np.testing.assert_allclose(mass("who"), mass("actual"))

    # Independent row permutations give the product of per-shooter means.
    def overlap(c, f):
        return np.column_stack([total(sign * z * ally(z * b)) for b in (0.5, prev) for z in (c, f)])

    actual = overlap(clear, focus)
    null = overlap(uniform, diffuse)
    equal = overlap(clear, visible)
    margins = np.c_[fixed, total(sign * clear)]
    for name, z in dict(
        weapon=weapon_summary,
        fixed=fixed,
        prior=np.c_[fixed, actual],
        margin=np.c_[margins, null],
        observed=np.c_[margins, actual],
        equal=np.c_[margins, equal],
        residual=np.c_[margins, null, actual - null],
    ).items():
        d, model = match(z)
        winners[name + "D"] = d
        winners[name + "R"] = model(bank["prior"])
        if name == "residual":
            winners["jointR"] = model(bank["residual"])
    tests_win = [
        (a + suffix, b + suffix)
        for a, b in [
            ("fixed", "weapon"),
            ("prior", "fixed"),
            ("observed", "margin"),
            ("observed", "equal"),
            ("residual", "margin"),
        ]
        for suffix in ["D", "R"]
    ] + [("jointR", "residualD"), ("jointR", "residualR"), ("priorR", "priorD"), ("priorR", "direct")]

    def reads(x):
        return ((total(x) > 0) & use).sum()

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
                    overlap=reads(clear * ally(clear)),
                    multi=reads(uniform * n[k] > 1),
                    line_diff=reads(abs(clear * ally(clear) - uniform * ally(uniform)) > 1e-9),
                    aim_diff=reads(abs(focus * ally(focus) - visible * ally(visible)) > 1e-9),
                    calls=take.sum(),
                    correct=ok.sum(),
                    false=(take & ~ok).sum(),
                    expected=peak[take].sum(),
                    half=(ok & (lead >= 0.5)).sum(),
                    second=(ok & (lead >= 1)).sum(),
                )
            )
    compare(rows, meta, g, use, 16, "concentration", split, scores, tests, ["pair", "shooter", "repeat", "trade"])
    compare(rows, meta, g, use, 16, "concentration_price", split, winners, tests + tests_win, ["winner"])
    print(audit[-1], flush=True)


if __name__ == "__main__":
    rows, audit = [], []
    run(partial(wrapper, cache={}, rows=rows, calls=[], extension=partial(study, audit=audit)), motion=True)
    for key, items in [("scores", rows), ("calls", audit)]:
        pd.DataFrame(items).to_csv(OUT / f"worldavengeconcentration16_{key}.csv", index=False, float_format="%.10f")
