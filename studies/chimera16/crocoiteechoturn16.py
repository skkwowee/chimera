"""Postplant first 12-degree yaw departure after quiet exact cues.
No sampled clear smoke-adjusted line in the previous half second.
Use the listener's pre-cue position and emitter bearing. Direction
uses the signed shortest yaw change. Compare matched earlier turns.
Predictions at +8 exclude 12 degree turns, shots and damage through that tick.
The reset target restarts the yaw threshold at +8 and ends at +40.
The original threshold starts at -1 and ends at +31, giving an
advantage to models already knowing partial progress through +8.
Death or round end before a turn is a negative. The paired timing
audit has no +8 filtering. Neither comparison implies hearing.
"""

import numpy as np
import pandas as pd
from crocoiteaidscore16 import g, m, plans
from johannseniteaudit16 import slot
from refugeaudio16 import FILE, development, peer, rounds


def wrap(x):
    return (x + 180) % 360 - 180


def sample(d):
    with np.load(FILE) as f:
        z = dict(f)
    a, b = z["shooter"], z["target"]
    delta = a[:, 3, 2:5] - b[:, 3, 2:5]
    dist = np.linalg.norm(delta, axis=1)
    bearing = np.rad2deg(np.arctan2(delta[:, 1], delta[:, 0]))
    gap = wrap(bearing - b[:, 3, 5])
    quiet = ~(z["prior"][:, -33:].any(1) | z["damage"][:, -33:].any(1))
    hidden = ~(z["history1"] | z["history9"] | z["history17"] | z["history33"] | z["clear"])
    good = (dist >= 100) & (dist <= 1100) & (abs(gap) >= 20) & (abs(gap) <= 155) & (a[:, 4, 0] > 0) & (b[:, 4, 0] > 0)
    keep = quiet & hidden & good
    n = len(gap)
    turns = np.zeros((n, 3))
    delay = np.full((n, 3), 999)
    ticks = np.zeros(n, int)
    for rid, start, _, x, _ev in rounds(d):
        ids = np.flatnonzero((z["r"] == rid) & keep)
        if not len(ids):
            continue
        for hole in np.flatnonzero((x == 0).all((1, 2))):
            assert hole > 0
            x[hole] = x[hole - 1]
        t = z["age"][ids]
        ticks[ids] = t + start
        j = z["j"][ids]
        np.testing.assert_allclose(x[t - 1, j, 5], b[ids, 3, 5])
        for h, k in enumerate((-33, -1, 8)):
            at = t + k
            look = at[:, None] + np.arange(1, 33)
            valid = look < len(x)
            at = at.clip(max=len(x) - 1)
            pose = x[look.clip(max=len(x) - 1), j[:, None]]
            v = wrap(pose[:, :, 5] - x[at, j, 5, None])
            first = valid & (pose[:, :, 0] > 0) & (abs(v) >= 12)
            found = first.any(1)
            u = first.argmax(1)
            direction = wrap(bearing[ids] - x[at, j, 5])
            signed = v[np.arange(len(u)), u] * direction
            turns[ids, h] = np.where(found, np.sign(signed), 0)
            delay[ids, h] = np.where(found, u + 1, 999)
    assert (ticks[keep] > 0).all()
    return z, keep, turns, delay, ticks, dist, gap


def main():
    d = development()[0]
    z, keep, turns, delay, ticks, dist, gap = sample(d)
    rows = []
    gun = z["gun"]
    for name, mask in (("shot", gun), ("step", ~gun)):
        r, reduce = plans(dict(r=z["r"], t=ticks), keep & mask)["round"]
        scores = reduce(np.c_[turns[:, :2], turns[:, :2] == 1, turns[:, :2] == -1].astype(float))
        meta = d.iloc[r].reset_index(drop=True)
        g.summarize(
            rows,
            meta,
            "timing",
            "paired",
            name,
            "after_vs_before",
            ["net", "toward", "away"],
            scores[:, 1::2],
            scores[:, ::2],
        )
        print("timing", name, (keep & mask).sum(), len(r), scores.mean(0))
    a, b = z["shooter"], z["target"]
    candidate = (
        keep
        & (delay[:, 1] > 9)
        & (z["fired"] > 8)
        & (z["loss"] > 8)
        & (z["end"] > 8)
        & (a[:, 5, 0] > 0)
        & (b[:, 5, 0] > 0)
    )
    ids = np.flatnonzero(candidate)
    other = peer(z)
    sign = np.sign(gap)

    def turn(h, l):
        return wrap(b[:, h, 5] - b[:, l, 5]) * sign

    pre = turn(3, 2)
    step = np.linalg.norm(b[:, 3, 2:5] - b[:, 2, 2:5], axis=1)
    x = np.c_[
        gun,
        dist,
        abs(gap),
        b[:, 3, 0],
        b[:, 3, 7],
        z["clock"],
        step,
        z["smoke"],
        z["steps"][:, -33:].sum(1),
        z["again"] <= 8,
        pre,
        abs(pre),
        turn(2, 1),
    ]

    def motion(u):
        return np.c_[u.clip(-12, 12), abs(u).clip(0, 12), u > 3, u < -3]

    now = turn(5, 3)
    old = wrap(b[:, 3, 5] - z["target9"][:, 5]) * sign

    def add(u):
        return np.c_[x, motion(u)][ids]

    arms = dict(base=x[ids], current=add(now), older=add(old), wrong=add(now[other]))
    r = z["r"][ids]
    for h, panel in ((1, "brier"), (2, "reset")):
        y = (turns[ids, h] == 1).astype(float)
        for split, cv in g.clocks(d, dict(r=np.array([], int)), r):
            p = {}
            for k, v in arms.items():
                forecast = np.zeros(len(ids))
                for tr, te in zip(*cv, strict=True):
                    train, st = m.transform(v, tr)
                    forecast[te] = m.expit(st(v[te]) @ m.logistic(train, y[tr], penalty=80))
                p[k] = forecast
            for name, mask in (("shot", gun), ("step", ~gun), ("distinct", other != np.arange(len(gun)))):
                rr, reduce = plans(dict(r=r, t=ticks[ids]), mask[ids])["round"]
                err = {k: reduce(((v - y) ** 2)[:, None]) for k, v in p.items()}
                for k, v in err.items():
                    if k != "current":
                        g.summarize(
                            rows,
                            d.iloc[rr].reset_index(drop=True),
                            panel,
                            split,
                            name,
                            k + "_vs_current",
                            ["toward"],
                            v,
                            err["current"],
                        )
                if split == "strict":
                    print(panel, name, len(rr), {k: float(v.mean()) for k, v in err.items()})
                if name == "distinct":
                    continue
                v = p["current"]
                for cut in (0.25, 0.4, 0.5):
                    q = np.flatnonzero(mask[ids] & (v >= cut))
                    if not len(q):
                        continue
                    q = q[np.lexsort((-v[q], ticks[ids[q]], r[q]))]
                    q = q[np.unique(r[q], return_index=True)[1]]
                    hits = q[y[q] > 0]
                    rows.append(
                        dict(
                            panel="alert" if h == 1 else "reset_alert",
                            split=split,
                            scope=name,
                            design="current",
                            endpoint="toward",
                            cut=cut,
                            n=len(q),
                            eligible=len(rr),
                            hits=len(hits),
                            forecast=v[q].mean(),
                            observed=y[q].mean(),
                            median_s=np.median(delay[ids[hits], h] - (9 if h == 1 else 0)) / 64
                            if len(hits)
                            else np.nan,
                        )
                    )
                    if split == "strict" and cut == 0.4:
                        print(name, len(hits), len(q), v[q].mean(), rows[-1]["median_s"])
                        for group in (hits, q[y[q] == 0]):
                            if not len(group):
                                continue
                            j = group[v[group].argmax()]
                            i = ids[j]
                            row = d.iloc[r[j]]
                            print(
                                row.demo,
                                row["round"],
                                ticks[i],
                                slot(z["i"][i]),
                                slot(z["j"][i]),
                                v[j],
                                turns[i, h],
                                delay[i, h] + (-1 if h == 1 else 8),
                            )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiteechoturn.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
