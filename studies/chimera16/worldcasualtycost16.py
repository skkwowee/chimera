"""Nested next casualty and resources at risk at +32. Development spectator only."""

from functools import partial

import numpy as np
import pandas as pd
from worldassistvalue16 import train
from worldpreaim16 import ROOT, fit
from worldutilityid16 import OUT, degrees, rays, rotate, run
from worldutilityid16 import fit as joint


def design(d, now, k, age, live, enemy, *, offset=32):
    n = len(d)
    end = np.zeros(n, int)
    for (s, demo), ix in d.groupby(["series", "demo"]).indices.items():
        with np.load(ROOT / f"{s}_{demo}.npz") as z:
            bounds = dict(zip(zip(z["r"], z["t"], z["p"], strict=True), z["remaining"], strict=True))
            end[ix] = [bounds[key] for key in zip(d.kill_row.iloc[ix], d.kill_tick.iloc[ix], k[ix], strict=True)]
    assert (end > offset).all()
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    y = np.full(n, 10)
    shots, hurt, dealt = np.zeros((3, n, 10))
    ties = 0
    for j, (key, t) in enumerate(zip(d.kill_row, d.kill_tick, strict=True)):
        lo, hi = np.searchsorted(log[:, 0], [key, key + 1])
        _, tick, s, v, gun, kind, hp = log[lo:hi].T
        dt = tick - t - offset
        death = (dt > 0) & (dt <= min(320, end[j] - offset)) & (kind == 1)
        if death.any():
            victims = np.unique(v[death & (dt == dt[death].min())])
            assert (victims >= 0).all() and (victims < 10).all() and live[j, victims].all()
            ties += int(len(victims) > 1)
            y[j] = victims[0]
        recent = (dt > -32) & (dt <= 0) & (s >= 0) & (s < 10) & (gun == 1)
        np.add.at(shots[j], s[recent & (kind == 2)], 1)
        hit = recent & (kind == 0) & (hp > 0) & (v >= 0) & (v < 10)
        np.add.at(hurt[j], v[hit], hp[hit])
        np.add.at(dealt[j], s[hit], hp[hit])
    print("next deaths, ties", (y < 10).sum(), ties, flush=True)
    wall, fog = rays(d, now, (age + offset) / 64)
    u, i = np.where(live)
    other = live[u] & (np.arange(10) // 5 != i[:, None] // 5)
    ready = (now[:, :, 8] > 0) & (now[:, :, 9] == 0)
    raw = wall * np.exp(-degrees(now) / 16) * ready[:, :, None]
    screened = raw * ~fog * (now[:, :, 14, None] < 0.1)
    near = np.exp(-np.linalg.norm(now[u, :, :3] - now[u, i, None, :3], axis=2) / 600)
    line = wall[u, :, i] & other
    z = np.c_[
        np.ones(len(u)),
        i >= 5,
        i == k[u],
        enemy[u, i],
        (age[u] + offset) / 6400,
        other.sum(1),
        live.sum(1)[u],
        now[u, i, 5:8] / [100, 100, 5000],
        now[u, i, 14] / 3,
        ready[u, i],
        shots[u, i] / 6,
        hurt[u, i] / 100,
        dealt[u, i] / 100,
        (near * other).max(1),
        line.sum(1),
        (raw[u, :, i] * other).max(1),
        (screened[u, :, i] * other).max(1),
        (raw[u, i] * other).max(1),
        (screened[u, i] * other).max(1),
    ]
    return z, u, i, y


def study(
    d, x, u, i, delay, actor, enemy, ids, sample, order, split, masks, *, now, k, age, cache, rows, extension=None
):
    n = len(d)
    live = now[:, :, 5] > 0
    ally = live & ~enemy
    win = (d.win.to_numpy() == (k >= 5)).astype(float)
    if not cache:
        cache.extend(design(d, now, k, age, live, enemy))
    z, u, i, y = cache
    values = now[:, :, 5:8] / [100, 100, 5000]
    peer = rotate(live)
    rotated = values[np.arange(n)[:, None], peer]
    state = [k >= 5, (age + 32) / 6400]
    for side in (enemy, ally):
        state.extend(
            [side.sum(1)]
            + [(side * now[:, :, j]).sum(1) / scale for j, scale in [(5, 100), (6, 100), (7, 5000), (14, 3)]]
        )
        np.testing.assert_allclose((values * side[:, :, None]).sum(1), (rotated * side[:, :, None]).sum(1))
    state = np.column_stack(state)
    balance = enemy.sum(1) - ally.sum(1)
    flags = np.c_[balance == -1, balance == 0, balance > 0]
    baseline = np.c_[state, flags]
    detail = []
    for side in (enemy, ally):
        sel = side[u, i]
        pool = np.zeros((n, 10))
        np.maximum.at(pool, u[sel], z[sel, 11:])
        detail.append(pool)
    raw = np.c_[baseline, *detail]
    event = np.where(y == 10, 0, 1 + enemy[np.arange(n), y.clip(max=9)].astype(int))
    rounds = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    weight = 1 / np.bincount(rounds)[rounds]
    if extension is not None:
        return extension(
            z, u, i, y, live, enemy, ally, raw, values, ids, sample, masks, win, weight, rounds, balance, split, rows
        )
    names = [
        "state",
        "balance",
        "risk",
        "side",
        "cost",
        "average",
        "swap",
        "rich",
        "rich_cost",
        "rich_side",
        "rich_avg",
        "rich_swap",
        "direct",
        "aux",
        "stack",
        "stack_aux",
    ]
    pred = {name: np.full(n, np.nan) for name in names}
    held = np.full((n, 11), np.nan)
    for tr, te in masks:
        nested = [(tr, ~tr)] + [(tr & (ids % 3 != f), tr & (ids % 3 == f)) for f in range(3)]
        assert np.all(np.sum([v for _, v in nested], axis=0) == 1)
        assert all(a.any() and v.any() and not np.intersect1d(ids[a], ids[v]).size for a, v in nested)
        p = joint(z, u, i, y, nested)
        held[te] = p[te]
        sideprob = []
        cost = []
        average = []
        swap = []
        for side in (enemy, ally):
            q = p[:, :10] * side
            mass = q.sum(1)
            sideprob.append(mass)
            cost.append((q[:, :, None] * values).sum(1))
            swap.append((q[:, :, None] * rotated).sum(1))
            average.append((side[:, :, None] * values).sum(1) * mass[:, None] / side.sum(1)[:, None])
        risk = np.column_stack(sideprob)
        np.testing.assert_allclose(risk.sum(1), 1 - p[:, 10], atol=1e-9)
        full = np.column_stack([risk, *cost])
        for name, design_matrix in zip(
            names[:12],
            [
                state,
                baseline,
                np.c_[state, risk],
                np.c_[baseline, risk],
                np.c_[baseline, full],
                np.column_stack([baseline, risk, *average]),
                np.column_stack([baseline, risk, *swap]),
                raw,
                np.c_[raw, full],
                np.c_[raw, risk],
                np.column_stack([raw, risk, *average]),
                np.column_stack([raw, risk, *swap]),
            ],
            strict=True,
        ):
            pred[name][te] = fit(
                np.c_[np.ones(n), design_matrix], win, None, ids, masks=[(tr, te)], sample_weight=weight
            )[te]
        result = train(raw, full, win, event, tr, te)
        for name, score in zip(names[-4:], result.T, strict=True):
            pred[name][te] = score
    assert all(np.isfinite(v).all() for v in pred.values())
    assert np.isfinite(held).all() and not held[:, :10][~live].any()
    print(
        split, "deaths expected, top correct", (1 - held[:, 10]).sum(), (held[:, :10].argmax(1) == y).sum(), flush=True
    )
    pairs = [
        ("state", "state"),
        ("balance", "state"),
        ("risk", "state"),
        ("side", "balance"),
        ("cost", "side"),
        ("cost", "balance"),
        ("cost", "average"),
        ("cost", "swap"),
        ("average", "side"),
        ("swap", "side"),
        ("rich", "balance"),
        ("rich_cost", "rich"),
        ("rich_side", "rich"),
        ("rich_avg", "rich_side"),
        ("rich_swap", "rich_side"),
        ("rich_cost", "rich_side"),
        ("rich_cost", "rich_avg"),
        ("rich_cost", "rich_swap"),
        ("rich_cost", "cost"),
        ("direct", "rich"),
        ("aux", "direct"),
        ("stack", "direct"),
        ("stack_aux", "aux"),
        ("stack_aux", "stack"),
    ]
    report(balance, n, weight, ids, sample, rounds, win, pred, pairs, split, rows, y, held)


def report(balance, n, weight, ids, sample, rounds, win, pred, pairs, split, rows, y, held):
    for group, mask in dict(
        all=np.ones(n, bool), down_one=balance == -1, even=balance == 0, ahead=balance > 0, behind=balance < -1
    ).items():
        wt = weight * mask
        count = np.bincount(ids, weights=wt)
        for name, ref in pairs:
            loss = (pred[name] - win) ** 2
            diff = loss - (pred[ref] - win) ** 2
            sums = np.bincount(ids, weights=wt * diff)
            lo, hi = np.quantile(sums[sample].sum(1) / count[sample].sum(1), [0.025, 0.975])
            rows.append(
                dict(
                    split=split,
                    group=group,
                    n=mask.sum(),
                    rounds=len(np.unique(rounds[mask])),
                    model=name,
                    ref=ref,
                    brier=np.average(loss, weights=wt),
                    delta=np.average(diff, weights=wt),
                    low=lo,
                    high=hi,
                    expected=np.average(pred[name], weights=wt),
                    deaths=int(((y < 10) & mask).sum()),
                    death_expected=(1 - held[mask, 10]).sum(),
                    victim_correct=(held[mask, :10].argmax(1) == y[mask]).sum(),
                    observed=np.average(win, weights=wt),
                )
            )
    print(split, flush=True)


if __name__ == "__main__":
    rows = []
    run(extension=partial(study, cache=[], rows=rows), include_state=True)
    pd.DataFrame(rows).to_csv(OUT / "worldcasualtycost16_scores.csv", index=False, float_format="%.10f")
