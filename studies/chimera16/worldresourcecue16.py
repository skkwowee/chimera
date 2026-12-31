"""Isolate live exposure from static casualty risk and resource dispersion. Development only."""

from functools import partial

import numpy as np
import pandas as pd
from worldcasualtycost16 import OUT, fit, joint, report, run, study


def compare(z, u, i, y, live, enemy, ally, raw, values, ids, sample, masks, win, weight, rounds, balance, split, rows):
    n = len(y)
    dispersion = []
    for side in (enemy, ally):
        mean = (values * side[:, :, None]).sum(1) / side.sum(1)[:, None]
        dispersion.append(np.sqrt((((values - mean[:, None]) ** 2) * side[:, :, None]).sum(1) / side.sum(1)[:, None]))
    held = np.full((n, 11), np.nan)
    pred = {}
    # One reproducible permutation within each live team, independent of outcomes.
    rng = np.random.default_rng(16)
    perm = np.broadcast_to(np.arange(10), live.shape).copy()
    for side in (enemy, ally):
        rr, jj = np.where(side)
        perm[rr, jj] = jj[np.lexsort((rng.random(len(rr)), rr))]
    np.testing.assert_array_equal(np.sort(perm, axis=1), np.broadcast_to(np.arange(10), live.shape))
    rules = {}
    for name, col in [("hurt", 13), ("near", 15), ("exposed", 17), ("clear", 18)]:
        rules[name] = np.zeros_like(live, dtype=float)
        rules[name][u, i] = 0.05 + z[:, col]
    for tr, te in masks:
        nested = [(tr, ~tr)] + [(tr & (ids % 3 != f), tr & (ids % 3 == f)) for f in range(3)]
        assert np.all(np.sum([v for _, v in nested], axis=0) == 1)
        assert all(a.any() and v.any() and not np.intersect1d(ids[a], ids[v]).size for a, v in nested)
        p = joint(z, u, i, y, nested)
        held[te] = p[te]
        static = joint(z[:, :10], u, i, y, nested)
        action = joint(np.delete(z, [7, 8, 9], axis=1), u, i, y, nested)
        risk = []
        costs = {a: [] for a in ("full", "static", "action", "uniform", "shuffle", *rules)}
        for side in (enemy, ally):
            mass = (p[:, :10] * side).sum(1)
            risk.append(mass)
            for name, weights in dict(
                full=p[:, :10],
                static=static[:, :10],
                action=action[:, :10],
                uniform=live,
                shuffle=p[np.arange(n)[:, None], perm],
                **rules,
            ).items():
                q = weights * side
                q = q * (mass / q.sum(1))[:, None]
                np.testing.assert_allclose(q.sum(1), mass)
                costs[name].append((q[:, :, None] * values).sum(1))
        cost = {name: np.column_stack(v) for name, v in costs.items()}
        core = np.column_stack([raw, *risk])
        base = np.column_stack([core, *dispersion])
        bank = dict(core=core, original=np.c_[core, cost["full"]], spread=base)
        bank.update({name: np.c_[base, v] for name, v in cost.items()})
        for j, name in enumerate(["hp", "armor", "gear"]):
            cols = [j, j + 3]
            bank[name] = np.c_[base, cost["full"][:, cols]]
            bank["no_" + name] = np.c_[base, np.delete(cost["full"], cols, axis=1)]
            hybrid = cost["static"].copy()
            hybrid[:, cols] = cost["full"][:, cols]
            bank["replace_" + name] = np.c_[base, hybrid]
        for name, x in bank.items():
            if name not in pred:
                pred[name] = np.full(n, np.nan)
            pred[name][te] = fit(np.c_[np.ones(n), x], win, None, ids, masks=[(tr, te)], sample_weight=weight)[te]
    assert all(np.isfinite(p).all() for p in pred.values())
    pairs = [
        ("core", "core"),
        ("original", "core"),
        ("spread", "core"),
        ("full", "original"),
        ("full", "spread"),
        ("full", "static"),
        ("full", "uniform"),
        ("full", "action"),
        ("action", "static"),
        ("full", "shuffle"),
        ("static", "spread"),
        ("uniform", "spread"),
        ("shuffle", "spread"),
    ]
    for key in rules:
        pairs.extend([("full", key), (key, "spread")])
    for name in ["hp", "armor", "gear"]:
        pairs.extend(
            [(name, "spread"), ("full", "no_" + name), ("no_" + name, "spread"), ("replace_" + name, "static")]
        )
    report(balance, n, weight, ids, sample, rounds, win, pred, pairs, split, rows, y, held)


if __name__ == "__main__":
    rows = []
    run(extension=partial(study, cache=[], rows=rows, extension=compare), include_state=True)
    pd.DataFrame(rows).to_csv(OUT / "worldresourcecue16_scores.csv", index=False, float_format="%.10f")
