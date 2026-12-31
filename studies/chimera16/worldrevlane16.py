"""Test trader distance to both endpoints and projected access. Development only."""

from functools import partial

import numpy as np
import pandas as pd
from worldopenrisk16 import OFF, ROOT, paths
from worldrevrole16 import OUT, main, prepare, rays, study


def prior(d, k, past):
    old = np.empty_like(past)
    victim = np.full(len(d), -1)
    np.testing.assert_array_equal(OFF[:2], [-32, -16])
    for (series, demo), ix in d.groupby(["series", "demo"]).indices.items():
        with np.load(ROOT / f"{series}_{demo}.npz") as z:
            keys = list(zip(z["r"], z["t"], z["p"], strict=True))
            idx = {key: h for h, key in enumerate(keys)}
            loc = [idx[key] for key in zip(d.trigger_row.iloc[ix], d.trigger_tick.iloc[ix], k[ix], strict=True)]
            assert all(keys.count(keys[h]) == 1 for h in loc)
            x = z["x"][loc, :2]
            np.testing.assert_array_equal(x[:, 1], past[ix])
            old[ix] = x[:, 0]
            victim[ix] = z["w"][loc]
    assert ((victim >= 0) & (victim < 10) & (victim // 5 != k // 5)).all()
    return old, victim


def select(d, past, age, live, k, roles, shots, base, angles, features, flags):
    elig = live & (roles == 4)
    n = len(d)
    r = np.arange(n)
    old, v = prior(d, k, past)
    assert not live[r, v].any() and (past[r, v, 5] > 0).all()
    missing = (old[:, :, 5] <= 0) & (past[:, :, 5] > 0)
    print("missing history", missing.sum(), flush=True)
    old[missing] = past[missing]
    wall, fog = rays(d, past, (age - 16) / 64)
    clear = (wall & ~fog & (past[:, :, 14, None] < 0.1))[r, :, k]
    e, a, b, probe = paths(d, past, old)
    keep = (b == k[e]) & elig[e, a]
    assert keep.sum() == elig.sum()

    def dist(target):
        return np.linalg.norm(past[:, :, :3] - past[r, target, None, :3], axis=2)

    dk, dv = dist(k), dist(v)

    def pick(cost):
        choice = np.where(elig, cost, np.inf).argmin(1)
        assert elig[r, choice].all()
        return choice

    choices = dict(killer=pick(dk), victim=pick(dv), sumdist=pick(dk + dv), clear=pick(dk + 1e5 * (~clear)))
    for mode, name in enumerate(["lane", "reverse", "peer"]):
        access = np.full(elig.shape, 4)
        at = probe[keep, mode, :, 2]
        access[e[keep], a[keep]] = np.where(at.any(1), 1 + at.argmax(1), 4)
        access[clear] = 0
        choices[name] = pick(1e5 * access + dk)

    def update(mask):
        pose = np.where((~elig | mask)[:, :, None], angles, base)
        return np.c_[features(pose), flags]

    opts = {name: update(np.arange(10) == ix[:, None]) for name, ix in choices.items()}
    opts["all"] = update(True)
    opts["union"] = update(
        (np.arange(10) == choices["killer"][:, None]) | (np.arange(10) == choices["victim"][:, None])
    )
    return partial(compare, opts, choices)


def compare(opts, choices, split, masks, ids, full, u, slot, first, labels, truth, lag, y, design, p, report, calls):
    pairs = [(a, "killer") for a in opts if a != "killer"] + [
        ("lane", "clear"),
        ("lane", "reverse"),
        ("lane", "peer"),
        ("all", "union"),
        ("union", "victim"),
    ]
    scores = study(
        opts,
        split,
        masks,
        ids,
        full,
        u,
        slot,
        first,
        labels,
        truth,
        lag,
        y,
        design,
        p,
        report,
        calls,
        comparisons=pairs,
    )
    if split != "series":
        return
    rows = []
    draws = np.random.default_rng(16).integers(ids.max() + 1, size=(3000, ids.max() + 1))
    for a, b in pairs:
        if a not in choices or b not in choices:
            continue
        diff = choices[a] != choices[b]
        actor = first // 10
        for task, mask, loss, ref in [
            ("event", diff, scores[a]["event"], scores[b]["event"]),
            ("trade", diff & (truth == 1), choices[a] != actor, choices[b] != actor),
            ("late", diff & (truth == 1) & (lag >= 32), choices[a] != actor, choices[b] != actor),
        ]:
            den = np.bincount(ids, weights=mask)[draws].sum(1)
            num = np.bincount(ids, weights=mask * (loss.astype(float) - ref))[draws].sum(1)
            valid = den > 0
            lo, hi = np.quantile(num[valid] / den[valid], [0.025, 0.975])
            rows.append(
                dict(
                    model=a,
                    ref=b,
                    task=task,
                    n=mask.sum(),
                    loss=loss[mask].mean(),
                    reference=ref[mask].mean(),
                    low=lo,
                    high=hi,
                    draws=valid.sum(),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "worldrevlane16_disagree.csv", index=False)
    for name, ix in choices.items():
        hit = (first // 10 == ix) & (truth == 1)
        print(name, hit.sum(), (hit & (lag >= 32)).sum(), flush=True)


if __name__ == "__main__":
    main(prepare=partial(prepare, selector=select), quarter=True, prefix="worldrevlane16")
