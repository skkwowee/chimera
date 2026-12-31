"""Forecast trades at the original shooter's kill using available pose samples only."""

from functools import partial

import numpy as np
import pandas as pd
from recoverfield16 import rays
from worldinjuryhelperfactor16 import OUT, data, degrees, evaluate, joint, linked, rotate
from worldinjurykillclock16 import finishes


def run(d, bank, hits, z, ix, a, b, t, log, x, prev, clear, helper, cues, *, extension=None):
    _, _, trade, actor = linked(d, hits, z, ix, a, b, t, log)
    keep = finishes(d, z, ix, a, b, t, log, hits, trade)
    last = np.searchsorted(z["off"], hits["injured_death"][keep], side="right") - 1
    keep[keep] = z["x"][ix[keep], last, a[keep], 5] > 0
    assert keep[trade].all() and keep.sum() == 4263
    d = d.loc[keep].reset_index(drop=True)
    ix, a, b, t, x, clear, helper, cues, trade, actor = [
        v[keep] for v in (ix, a, b, t, x, clear, helper, cues, trade, actor)
    ]
    at = hits["injured_death"][keep]
    delay = hits["shooter_death"][keep] - at
    t = t + at
    n = len(d)
    loc = np.searchsorted(z["off"], at, side="right") - 1
    age = at - z["off"][loc]
    assert ((age >= 0) & (age < 8)).all()
    now = z["x"][ix, loc].copy()
    recent = np.zeros_like(cues)
    for q, key in enumerate(z["r"][ix]):
        lo, hi = np.searchsorted(log[:, 0], [key, key + 1])
        _, tick, s, v, gun, kind, hp = log[lo:hi].T
        dt = tick - t[q]
        died = (dt <= 0) & (dt > -at[q]) & (kind == 1) & (v >= 0) & (v < 10)
        now[q, v[died].astype(int), 5] = 0
        use = (dt <= 0) & (dt > -32) & (s >= 0) & (s < 10)
        for col, mask in enumerate([(kind == 2) & (gun == 1), kind == 3, (kind == 0) & (v == a[q]) & (hp > 0)]):
            ok = use & mask
            np.maximum.at(recent[q, :, col], s[ok].astype(int), np.exp(dt[ok] / 12))
    live = helper & (now[:, :, 5] > 0)
    print(
        "missing trader and shooter",
        (~live[trade, actor[trade]]).sum(),
        (now[np.arange(n), a, 5] <= 0).sum(),
        "pose alone",
        (z["x"][ix, loc, a, 5] <= 0).sum(),
        flush=True,
    )
    assert live[trade, actor[trade]].all() and (now[np.arange(n), a, 5] > 0).all()
    multi = trade & (live.sum(1) > 1)
    print(
        "kills, trades, multi, median pose age and remaining",
        n,
        trade.sum(),
        multi.sum(),
        np.median(age),
        np.median(64 - at),
    )
    wall, fog = rays(d, now, (t - age - z["start"][ix]) / 64)
    updated = wall & ~fog & (now[:, :, 14, None] < 0.1)
    u, i = np.where(live)
    j = a[u]
    peer = rotate(live)[u, i]
    common = np.c_[
        np.ones(len(u)),
        (64 - at[u]) / 64,
        age[u] / 8,
        live[u].sum(1) / 4,
        x[u, b[u], 5] / 100,
        np.exp(-np.linalg.norm(x[u, i, :3] - x[u, b[u], :3], axis=1) / 450),
    ]

    def features(p, line, angles):
        f = angles[u, i, j]
        sight = line[u, i, j]
        ready = (p[u, i, 8] > 0) & (p[u, i, 9] == 0)
        return np.c_[
            common,
            p[u, j, 5] / 100,
            p[u, i, 5] / 100,
            np.exp(-np.linalg.norm(p[u, i, :3] - p[u, j, :3], axis=1) / 600),
            ready,
            sight,
            f,
            sight * f,
            sight * f * ready,
            line[u, j, i] * angles[u, j, i],
        ]

    oldaim = np.exp(-degrees(x) / 16)
    aim = np.exp(-degrees(now) / 16)
    old = features(x, clear, oldaim)
    current = features(now, updated, aim)
    swap = now.copy()
    swap[u, i, 3:5] = now[u, peer, 3:5]
    wrong = features(now, updated, np.exp(-degrees(swap) / 16))
    models = dict(
        injury=np.c_[old, cues[u, i]],
        geometry=np.c_[current, cues[u, i]],
        events=np.c_[old, recent[u, i]],
        update=np.c_[current, recent[u, i]],
        swap=np.c_[wrong, recent[u, i]],
        history=np.c_[current, recent[u, i], clear[u, i, j], oldaim[u, i, j], clear[u, i, j] * oldaim[u, i, j]],
    )
    if extension is not None:
        return extension(
            d,
            z,
            ix,
            t,
            at,
            age,
            log,
            a,
            live,
            u,
            i,
            j,
            trade,
            actor,
            delay,
            models["update"],
            features,
            updated,
            aim,
            recent,
        )
    rounds = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    wt = 1 / np.bincount(rounds)[rounds]
    ids = np.unique(d.series.to_numpy(), return_inverse=True)[1]
    sample = np.random.default_rng(16).integers(ids.max() + 1, size=(3000, ids.max() + 1))
    names = d.pair.str.split("|", regex=False)
    rows = []
    calls = []
    for split, fold in [
        ("series", ids % 5),
        ("maps", np.unique(d["map"].to_numpy(), return_inverse=True)[1]),
        ("teams", np.unique(d.pair.to_numpy(), return_inverse=True)[1]),
    ]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(ids, ids[te])
            if split == "teams":
                tr &= names.map(set(names[te].explode()).isdisjoint).to_numpy()
            assert tr.any() and not np.isin(ids[te], ids[tr]).any()
            masks.append((tr, te))
        train, test = map(np.stack, zip(*masks, strict=True))
        assert (test.sum(0) == 1).all()
        print(split, len(masks), flush=True)

        blocks = [(tr * wt / wt[tr].mean(), te) for tr, te in masks]
        probs = {k: joint(v, u, i, actor, blocks)[:, :10] for k, v in models.items()}
        for task, group in [("trade", np.ones(n, bool)), ("identity", multi)]:
            w = wt * group
            totals = np.bincount(ids, weights=w)
            losses = {}
            top = {}
            for name, v in probs.items():
                mass = v.sum(1)
                assert not v[~live].any()
                if task == "identity":
                    losses[name] = ((v / mass.clip(1e-30)[:, None] - np.eye(11)[actor, :10]) ** 2).sum(1)
                    top[name] = (v.argmax(1)[multi] == actor[multi]).sum()
                    continue
                losses[name] = (mass - trade) ** 2
                for cut in [0.1, 0.2, 0.4, 0.6]:
                    ix0 = np.flatnonzero(mass >= cut)
                    order = ix0[np.lexsort((-mass[ix0], t[ix0], rounds[ix0]))]
                    take = order[np.unique(rounds[order], return_index=True)[1]]
                    good = take[trade[take]]
                    calls.append(
                        dict(
                            split=split,
                            model=name,
                            cut=cut,
                            calls=len(take),
                            correct=len(good),
                            false=len(take) - len(good),
                            expected=mass[take].sum(),
                            actor_correct=(v[good].argmax(1) == actor[good]).sum(),
                            positive_rounds=len(np.unique(rounds[trade])),
                            lead_s=np.median(delay[good]) / 64 if len(good) else None,
                            quarter=(delay[good] >= 16).sum(),
                        )
                    )
            for ref in losses:
                if ref == "update":
                    continue
                diff = losses["update"] - losses[ref]
                sums = np.bincount(ids, weights=w * diff)
                low, high = np.quantile(sums[sample].sum(1) / totals[sample].sum(1), [0.025, 0.975])
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        n=group.sum(),
                        model="update",
                        ref=ref,
                        brier=w @ losses["update"] / w.sum(),
                        reference=w @ losses[ref] / w.sum(),
                        delta=w @ diff / w.sum(),
                        low=low,
                        high=high,
                        correct=top.get("update"),
                        other_correct=top.get(ref),
                    )
                )
    for tag, values in dict(scores=rows, calls=calls).items():
        pd.DataFrame(values).to_csv(OUT / f"worldinjurylandmark16_{tag}.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    data(extension=partial(evaluate, extension=run, with_log="helpers"))
