"""Predict observed mutual openings from kill-time poses including nonopeners."""

import numpy as np
import pandas as pd
from gapcorner16 import paths
from worldmutualgate16 import OUT, degrees, fit, joint, openings


def study(d, x, k, age, initial, ix, src, dst, h, label, wait, log, *, extension=None):
    past, now = x[:, 0], x[:, 1]
    wall, fog, mutual = initial
    live = now[:, :, 5] > 0
    r, a, b = np.where(live[:, :5, None] & live[:, None, 5:] & ~mutual)
    b += 5
    n = len(r)
    print("eligible,open", n, len(ix), flush=True)
    lookup = np.full(wall.shape, -1)
    lookup[r, a, b] = np.arange(n)
    take = lookup[ix, src, dst]
    assert (take >= 0).all() and len(np.unique(take)) == len(ix)
    opened = np.zeros(n, bool)
    opened[take] = True
    y = np.full(n, 2)
    y[take] = label
    lead = np.zeros(n, int)
    lead[take] = 8 * h + wait
    onset = np.zeros(n, int)
    onset[take] = 8 * h
    shots = np.zeros_like(live, float)
    prior = np.zeros_like(wall, bool)
    for j, (key, t) in enumerate(zip(d.trigger_row, d.trigger_tick, strict=True)):
        lo, hi = np.searchsorted(log[:, 0], [key, key + 1])
        _, tick, s, v, gun, kind, hp = log[lo:hi].T
        dt = tick - t
        valid = (dt <= 0) & (s >= 0) & (s < 10)
        fire = valid & (dt > -16) & (gun == 1) & (kind == 2)
        np.maximum.at(shots[j], s[fire], np.exp(dt[fire] / 8))
        dmg = valid & (dt > -32) & (kind == 0) & (hp > 0) & (v >= 0) & (v < 10)
        prior[j, s[dmg], v[dmg]] = True
    # The 32 ticks immediately before forecast remain inside every fresh-opening lookback.
    recent = prior[r, a, b] | prior[r, b, a]
    assert not opened[recent].any()
    invalid = live & (past[:, :, 5] <= 0)
    print("missing history", invalid.sum(), flush=True)
    past = past.copy()
    past[invalid] = now[invalid]
    e, s, v, data = paths(d, now, past)
    ind = np.full(wall.shape, -1)
    ind[e, s, v] = np.arange(len(e))
    assert (ind[r, a, b] >= 0).all() and (ind[r, b, a] >= 0).all()
    proj = data[ind[r, a, b], :, :2, :]
    rev = data[ind[r, b, a], :, :2, :]
    # Both orientations must be clear under the same single-player or joint displacement.
    probes = proj & rev[:, :, :, [1, 0, 2]]
    lock = np.exp(-degrees(now) / 16)
    speed = np.linalg.norm(now[:, :, :2] - past[:, :, :2], axis=2).clip(0, 64) / 64
    near = np.exp(-np.linalg.norm(now[r, a, :3] - now[r, b, :3], axis=1) / 600)

    def side(i, j):
        return np.c_[
            i == k[r],
            shots[r, i],
            speed[r, i],
            invalid[r, i],
            wall[r, i, j],
            fog[r, i, j],
            now[r, i, 14].clip(0, 3),
            lock[r, i, j],
            now[r, i, 5] / 100,
            now[r, i, 7] / 5000,
        ]

    left, right = side(a, b), side(b, a)
    base = np.c_[np.ones(n), near, age[r] / 6400, recent, left + right, np.minimum(left, right)]
    corner = np.c_[base, probes[:, 3:].reshape(n, -1)]
    bank = dict(base=base, corner=corner)
    for j, name in enumerate(["motion", "reverse", "peer"]):
        bank[name] = np.c_[corner, probes[:, j, :2, :].reshape(n, -1)]
    # Symmetric pair model for direction given an opening. Only training positives enter the fit.
    pair = np.c_[np.ones(n), near, left, right]
    z = np.stack([pair, np.c_[np.ones(n), near, right, left]], axis=1).reshape(2 * n, -1)
    if extension is not None:
        return extension(d, now, k, age, r, a, b, bank, z, opened, y)
    series = d.series.to_numpy()[r]
    ids = np.unique(series, return_inverse=True)[1]
    sample = np.random.default_rng(16).integers(ids.max() + 1, size=(3000, ids.max() + 1))
    keys = d.trigger_row.to_numpy()[r]
    clock = d.trigger_tick.to_numpy()[r]
    wt = 1 / np.bincount(keys)[keys]
    count = np.bincount(ids, weights=wt)
    names = d.pair.str.split("|", regex=False)
    rows = []
    for split, fold in [
        ("series", ids % 5),
        ("maps", np.unique(d["map"].to_numpy()[r], return_inverse=True)[1]),
        ("teams", np.unique(d.pair.to_numpy()[r], return_inverse=True)[1]),
    ]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(series, series[te])
            if split == "teams":
                blocked = set(names.iloc[np.unique(r[te])].explode())
                tr &= names.map(blocked.isdisjoint).to_numpy()[r]
            assert not np.intersect1d(series[tr], series[te]).size
            masks.append((tr, te))
        pred = {name: fit(design, opened, fold, series, masks=masks) for name, design in bank.items()}
        # No inference mask depends on the future opening.
        q = joint(
            z, np.repeat(np.arange(n), 2), np.tile([0, 1], n), y, [(tr & opened, te) for tr, te in masks], slots=2
        )
        for task in ["opening", "direction"]:
            scores = {}
            for name, p in pred.items():
                if task == "opening":
                    loss = (p - opened) ** 2
                    conf = p
                    correct = opened
                    delta = onset
                else:
                    mass = p[:, None] * q[:, :2]
                    loss = ((np.c_[mass, 1 - mass.sum(1)] - np.eye(3)[y]) ** 2).sum(1)
                    conf = mass.max(1)
                    correct = mass.argmax(1) == y
                    delta = lead
                scores[name] = (loss, conf, correct, delta)
            for name, ref in [
                ("base", "base"),
                ("corner", "base"),
                ("motion", "base"),
                ("motion", "corner"),
                ("motion", "reverse"),
                ("motion", "peer"),
                ("reverse", "corner"),
                ("peer", "corner"),
            ]:
                loss, conf, correct, delta = scores[name]
                diff = loss - scores[ref][0]
                sums = np.bincount(ids, weights=wt * diff)
                lo, hi = np.quantile(sums[sample].sum(1) / count[sample].sum(1), [0.025, 0.975])
                for policy in ["first", "replay"]:
                    if policy == "first":
                        rank = np.lexsort((b, a, -conf, clock, keys))
                        pool = rank[conf[rank] >= 0.2]
                        calls = pool[np.unique(keys[pool], return_index=True)[1]]
                    else:
                        rank = np.argsort(-conf, kind="stable")
                        calls = rank[np.sort(np.unique(keys[rank], return_index=True)[1])[:150]]
                    hits = calls[correct[calls]]
                    rows.append(
                        dict(
                            split=split,
                            task=task,
                            policy=policy,
                            model=name,
                            ref=ref,
                            n=n,
                            rounds=len(np.unique(keys)),
                            positive_rounds=len(np.unique(keys[opened if task == "opening" else y < 2])),
                            brier=np.average(loss, weights=wt),
                            delta=np.average(diff, weights=wt),
                            low=lo,
                            high=hi,
                            calls=len(calls),
                            expected=conf[calls].sum(),
                            hits=len(hits),
                            false_calls=len(calls) - len(hits),
                            half_second=(delta[hits] >= 32).sum(),
                            median_lead=np.median(delta[hits]) / 64 if len(hits) else -1,
                        )
                    )
        print(split, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "worldearlygate16_scores.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    openings(extension=study)
