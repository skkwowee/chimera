"""Next directed gun damage, trade survival and player resources. Development only."""

from functools import partial

import numpy as np
import pandas as pd
from worldcasualtycost16 import OUT, ROOT, degrees, fit, joint, rays, report, rotate, run, study


def contacts(d, now, k, age, live, z, u, i):
    n = len(d)
    end = np.zeros(n, int)
    for (s, demo), ix in d.groupby(["series", "demo"]).indices.items():
        with np.load(ROOT / f"{s}_{demo}.npz") as f:
            bounds = dict(zip(zip(f["r"], f["t"], f["p"], strict=True), f["remaining"], strict=True))
            end[ix] = [bounds[key] for key in zip(d.kill_row.iloc[ix], d.kill_tick.iloc[ix], k[ix], strict=True)]
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    target = np.full(n, 100)
    ties = 0
    records = []
    for j, (key, t) in enumerate(zip(d.kill_row, d.kill_tick, strict=True)):
        lo, hi = np.searchsorted(log[:, 0], [key, key + 1])
        _, tick, s, v, gun, kind, hp = log[lo:hi].T
        dt = tick - t - 32
        horizon = min(320, end[j] - 32)
        future = (dt > 0) & (dt <= horizon)
        hit = (
            future
            & (kind == 0)
            & (gun == 1)
            & (hp > 0)
            & (s >= 0)
            & (s < 10)
            & (v >= 0)
            & (v < 10)
            & (s // 5 != v // 5)
        )
        if not hit.any():
            continue
        at = dt[hit].min()
        edges = np.unique((10 * s + v)[hit & (dt == at)])
        if len(edges) != 1:
            ties += 1
            continue
        target[j] = edges[0]
        a, b = divmod(edges[0], 10)
        assert live[j, a] and live[j, b]
        death = future & (kind == 1)
        kill = death & (s == a) & (v == b) & (dt >= at)
        converted = kill.any()
        trade = False
        survives = False
        if converted:
            reply = death & (v == a) & (dt > dt[kill].min()) & (s >= 0) & (s < 10) & (s // 5 == b // 5) & (s != b)
            if reply.any():
                c = s[reply].item()
                trade = not (death & (v == c) & (dt <= dt[reply].item())).any()
                survives = trade and not (death & (v == c)).any()
        mates = live[j] & (np.arange(10) // 5 == b // 5)
        mates[b] = False
        hp0 = now[j, :, 5]
        group = "other"
        if mates.any():
            if hp0[b] <= 25 and hp0[mates].max() >= 75:
                group = "low"
            if hp0[b] >= 75 and hp0[mates].min() <= 25:
                group = "high"
        records.append(
            dict(
                group=group,
                converted=converted,
                instant=(kill & (dt == at)).any(),
                trade=trade,
                survives=survives,
                truncated=horizon < 320,
            )
        )
    print("ties", ties, flush=True)
    df = pd.DataFrame(records)
    summary = df.groupby("group").sum().assign(n=df.groupby("group").size())
    summary.to_csv(OUT / "worldcontactcost16_sequences.csv")
    print(summary, flush=True)
    wall, fog = rays(d, now, (age + 32) / 64)
    angle = np.exp(-degrees(now) / 16)
    r, a, b = np.where(live[:, :, None] & live[:, None, :] & (np.arange(10)[:, None] // 5 != np.arange(10) // 5))
    lookup = np.full(live.shape, -1)
    lookup[u, i] = np.arange(len(i))
    near = np.exp(-np.linalg.norm(now[r, a, :3] - now[r, b, :3], axis=1) / 600)

    def player(h, j):
        row = lookup[r, h]
        return np.c_[
            z[row][:, [2, 7, 8, 9, 10, 11, 12, 13, 14]],
            wall[r, h, j],
            fog[r, h, j],
            angle[r, h, j],
            angle[r, h, j] * wall[r, h, j] * ~fog[r, h, j],
        ]

    edge = np.c_[np.ones(len(r)), a >= 5, age[r] / 6400, near, player(a, b), player(b, a)]
    return edge, r, a, b, target


def compare(
    z,
    u,
    i,
    y,
    live,
    enemy,
    ally,
    raw,
    values,
    ids,
    sample,
    masks,
    win,
    weight,
    rounds,
    balance,
    split,
    rows,
    *,
    context,
    store,
):
    if not store:
        store.extend(contacts(*context, live, z, u, i))
    edge, r, a, b, target = store
    n = len(y)
    held = np.full((n, 11), np.nan)
    hits = np.full((n, 101), np.nan)
    pred = {}
    peer = rotate(live)
    hp = values[:, :, 0]
    alt = hp[np.arange(n)[:, None], peer]
    for tr, te in masks:
        nested = [(tr, ~tr)] + [(tr & (ids % 3 != f), tr & (ids % 3 == f)) for f in range(3)]
        assert np.all(np.sum([v for _, v in nested], axis=0) == 1)
        assert all(not np.intersect1d(ids[t], ids[v]).size for t, v in nested)
        p = joint(z, u, i, y, nested)
        held[te] = p[te]
        h = joint(edge, r, 10 * a + b, target, nested, slots=100)
        hits[te] = h[te]
        matrix = h[:, :100].reshape(n, 10, 10)
        src, dst = matrix.sum(2), matrix.sum(1)
        mass, cost, side, giver, taker, swap = [], [], [], [], [], []
        for team in (enemy, ally):
            q = p[:, :10] * team
            mass.append(q.sum(1))
            cost.append((q[:, :, None] * values).sum(1))
            side.append((src * team).sum(1))
            giver.append((src * team * hp).sum(1))
            taker.append((dst * team * hp).sum(1))
            swap.extend([(src * team * alt).sum(1), (dst * team * alt).sum(1)])
        np.testing.assert_allclose(sum(side), 1 - h[:, 100], atol=1e-8)
        base = np.column_stack([raw, *mass, *cost])
        direction = np.column_stack([base, *side])
        bank = dict(
            base=base,
            direction=direction,
            giver=np.column_stack([direction, *giver]),
            taker=np.column_stack([direction, *taker]),
            both=np.column_stack([direction, *giver, *taker]),
            swap=np.column_stack([direction, *swap]),
        )
        for name, x in bank.items():
            if name not in pred:
                pred[name] = np.full(n, np.nan)
            pred[name][te] = fit(np.c_[np.ones(n), x], win, None, ids, masks=[(tr, te)], sample_weight=weight)[te]
    assert all(np.isfinite(v).all() for v in pred.values())
    pairs = [
        ("base", "base"),
        ("direction", "base"),
        ("giver", "direction"),
        ("taker", "direction"),
        ("both", "direction"),
        ("both", "base"),
        ("both", "swap"),
        ("swap", "direction"),
        ("both", "giver"),
        ("both", "taker"),
    ]
    report(balance, n, weight, ids, sample, rounds, win, pred, pairs, split, rows, y, held)
    for row in rows:
        if row["split"] == split:
            row.update(
                all_hit_events=(target < 100).sum(),
                all_hit_expected=(1 - hits[:, 100]).sum(),
                all_hit_correct=(hits[:, :100].argmax(1) == target).sum(),
            )


def bridge(d, *args, store, **kwargs):
    return study(
        d,
        *args,
        **kwargs,
        extension=partial(compare, context=(d, kwargs["now"], kwargs["k"], kwargs["age"]), store=store),
    )


if __name__ == "__main__":
    rows = []
    run(extension=partial(bridge, cache=[], rows=rows, store=[]), include_state=True)
    pd.DataFrame(rows).to_csv(OUT / "worldcontactcost16_scores.csv", index=False, float_format="%.10f")
