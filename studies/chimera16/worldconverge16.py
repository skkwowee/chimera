"""Convergence toward the current carrier's nearer site. Spectator development only."""

from functools import partial

import numpy as np
import pandas as pd
from worldchaincarrier16 import OUT, ROOT, distances, evaluate, fit, main, rotate, study, train, winner
from worldpreaim16 import OFF


def before(d, plant):
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    deaths = log[log[:, 5] == 1]
    next_tick = np.full(len(d), np.inf)
    for j, (key, t, end) in enumerate(zip(d.kill_row, d.kill_tick, d.round_end, strict=True)):
        lo, hi = np.searchsorted(deaths[:, 0], [key, key + 1])
        a = deaths[lo:hi, 1]
        assert (a == t).sum() == 1
        later = a[(a > t) & (a <= end)]
        if len(later):
            next_tick[j] = later.min()
    target = plant & (d.plant_tick.to_numpy() < next_tick)
    print(
        "plant, before, ties",
        plant.sum(),
        target.sum(),
        (plant & (d.plant_tick.to_numpy() == next_tick)).sum(),
        flush=True,
    )
    return target


def run(d, x, event, win, series, ids, sample, w, now, k, base, plant, c4, line, route):
    n = len(d)
    r = np.arange(n)
    past = np.zeros_like(now)
    for (s, demo), ix in d.groupby(["series", "demo"]).indices.items():
        with np.load(ROOT / f"{s}_{demo}.npz") as f:
            keys = pd.MultiIndex.from_arrays([f[j] for j in ("r", "t", "p", "w")])
            a = d.iloc[ix]
            take = keys.get_indexer(pd.MultiIndex.from_arrays([a.kill_row, a.kill_tick, k[ix], a.fallen]))
            assert (take >= 0).all()
            z = f["x"]
            np.testing.assert_array_equal(z[take, list(OFF).index(0)], now[ix])
            past[ix] = z[take, list(OFF).index(-32)]
    old = distances(d, past)[1]
    valid = (now[:, :, 5] > 0) & (past[:, :, 5] > 0) & (np.linalg.norm(now[:, :, :3] - past[:, :, :3], axis=2) < 180)
    a = c4.argmax(1)
    has = c4.any(1) & valid[r, a]
    home = route[r, a].argmax(1)

    def movement(site):
        return np.clip(7.2 * np.log(line[r, :, site].clip(1e-10) / old[r, :, site].clip(1e-10)), -1, 1) * valid

    m = movement(home)
    close = route[r, :, home]
    mates = valid & ~c4 & (np.arange(10) < 5)
    ct = valid & (np.arange(10) >= 5)
    choice = has & (mates.sum(1) >= 2)

    def block(v):
        own = v[r, a]

        def team(mask):
            near = (mask * close).argmax(1)
            return np.c_[
                (mask * v).sum(1) / 4,
                (mask * v * close).sum(1) / 4,
                v[r, near] * mask.any(1),
                (mask & (v > 0.2)).sum(1) / 4,
                (mask * v * own[:, None]).sum(1) / 4,
            ]

        return has[:, None] * np.c_[own, own * close[r, a], team(mates), team(ct)]

    real = block(m)
    perm = np.where(mates | ct, rotate(mates | ct), np.arange(10))
    np.testing.assert_array_equal(np.sort(perm, axis=1), np.broadcast_to(np.arange(10), perm.shape))
    shuffled = m[r[:, None], perm]
    for mask in (mates, ct):
        np.testing.assert_allclose((mask * shuffled).sum(1), (mask * m).sum(1), atol=1e-10)
    swapped = block(shuffled)
    assert np.array_equal(real[:, :2], swapped[:, :2])
    solo = real.copy()
    solo[:, 2:] = 0
    bank = dict(static=real * 0, solo=solo, team=real, swap=swapped, opposite=block(movement(1 - home)))
    rows = []
    early = before(d, plant)
    for split, fold in [("series", ids % 5), ("maps", np.unique(d["map"], return_inverse=True)[1])]:
        for task, target in [
            ("before", early),
            ("plant", plant),
            ("before_weighted", early),
            ("plant_weighted", plant),
            ("winner", win),
        ]:
            preds = {}
            for name, extra in bank.items():
                raw = np.c_[x, base, extra]
                if task == "winner":
                    p = np.full(n, np.nan)
                    for f in np.unique(fold):
                        te = fold == f
                        tr = ~np.isin(series, series[te])
                        p[te] = train(raw, np.zeros((n, 2)), win, event, tr, te, direct_seeds=True).mean(1)
                else:
                    p = fit(
                        np.c_[np.ones(n), raw],
                        target,
                        fold,
                        series,
                        sample_weight=w if task.endswith("_weighted") else None,
                    )
                assert np.isfinite(p).all()
                preds[name] = p
            for group, mask in [("all", np.ones(n, bool)), ("choice", choice)]:
                wt = w * mask
                count = np.bincount(ids, weights=wt)
                for name, ref in [
                    ("static", "static"),
                    ("solo", "static"),
                    ("team", "static"),
                    ("team", "solo"),
                    ("team", "swap"),
                    ("team", "opposite"),
                    ("swap", "static"),
                    ("opposite", "static"),
                ]:
                    p = preds[name]
                    loss = (p - target) ** 2
                    diff = loss - (preds[ref] - target) ** 2
                    sums = np.bincount(ids, weights=wt * diff)
                    lo, hi = np.quantile(sums[sample].sum(1) / count[sample].sum(1), [0.025, 0.975])
                    rows.append(
                        dict(
                            split=split,
                            task=task,
                            group=group,
                            n=mask.sum(),
                            model=name,
                            ref=ref,
                            brier=np.average(loss, weights=wt),
                            delta=np.average(diff, weights=wt),
                            low=lo,
                            high=hi,
                            expected=np.average(p, weights=wt),
                            observed=np.average(target, weights=wt),
                        )
                    )
            print(split, task, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "worldconverge16_scores.csv", index=False, float_format="%.10f")


def bridge(d, k, now, *args):
    return winner(d, k, now, *args, extension=partial(evaluate, now=now, k=k, extension=run))


if __name__ == "__main__":
    main(extension=partial(study, winner=bridge))
