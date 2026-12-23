"""Pre-motion postplant turn prediction at a quiet emitter cue.
All poses end at -1. Only cue type and occurrence use tick zero.
Require the listener to stay within three yaw degrees of the -9
anchor through -1, no shots or damage at -32..-1, and the original
blocked-line samples. Predict first 12 degree yaw departure over
0..31 directed toward the frozen bearing. A death or round ending
before the turn counts as a miss. First calls break ties by probability.
No filtering on cue-tick survival or response. No perception claim.
The any-turn endpoint combines both directions. The separate conditional
direction model tests only those with an observed turn, never used to
decide whether to issue an alert. Held is within one degree of -17 through
-1. Wrong uses another live teammate if one exists, otherwise self.
"""

import numpy as np
import pandas as pd
from crocoiteechoturn16 import FILE, development, g, m, plans, rounds, slot, wrap


def prepare(d):
    with np.load(FILE) as f:
        z = dict(f)
    a, b = z["shooter"][:, 3], z["target"][:, 3]
    diff = a[:, 2:5] - b[:, 2:5]
    dist = np.linalg.norm(diff, axis=1)
    gap = wrap(np.rad2deg(np.arctan2(diff[:, 1], diff[:, 0])) - b[:, 5])
    hidden = ~(z["history1"] | z["history9"] | z["history17"] | z["history33"] | z["clear"])
    quiet = ~(z["prior"][:, -33:-1].any(1) | z["damage"][:, -33:-1].any(1))
    good = hidden & quiet & (dist >= 100) & (dist <= 1100) & (abs(gap) >= 20) & (abs(gap) <= 155)
    records = []
    for rid, start, bomb, x, _ev in rounds(d):
        q = np.flatnonzero((z["r"] == rid) & good)
        if not len(q):
            continue
        for hole in np.flatnonzero((x == 0).all((1, 2))):
            assert hole > 0
            x[hole] = x[hole - 1]
        t = z["age"][q]
        j = z["j"][q]
        stable = abs(wrap(x[t[:, None] + np.arange(-9, 0), j[:, None], 5] - x[t - 9, j, 5, None])).max(1) < 3
        q, t, j = q[stable], t[stable], j[stable]
        if not len(q):
            continue
        loc = x[t - 1, j]
        np.testing.assert_array_equal(loc, b[q])
        times = t[:, None] + np.arange(32)
        future = x[times.clip(max=len(x) - 1), j[:, None]]
        yaw = wrap(future[:, :, 5] - loc[:, None, 5])
        crossed = (abs(yaw) >= 12) & (future[:, :, 0] > 0) & (times < len(x))
        first = crossed.argmax(1)
        result = np.where(crossed.any(1), np.sign(yaw[np.arange(len(t)), first] * gap[q]), 0)
        live = x[t - 1, :, 0] > 0
        allies = live & (np.arange(10) // 5 == j[:, None] // 5)
        ally = allies & (np.arange(10) != j[:, None])
        shift = (np.arange(10) - j[:, None]) % 10
        peer = np.where(ally.any(1), np.where(ally, shift, 10).argmin(1), j)

        def context(actor, lag, x=x, t=t, q=q):
            p = x[t - lag, actor]
            old = x[t - lag - 16, actor]
            prev = x[t - lag - 8, actor]
            u = x[t - lag, z["i"][q], 2:5] - p[:, 2:5]
            bearing = wrap(np.rad2deg(np.arctan2(u[:, 1], u[:, 0])) - p[:, 5])
            v = p[:, 2:5] - old[:, 2:5]
            norm = np.linalg.norm(v, axis=1)
            look = wrap(p[:, 5] - prev[:, 5]) * np.sign(bearing)
            prior = wrap(prev[:, 5] - old[:, 5]) * np.sign(bearing)
            return np.c_[
                norm,
                np.linalg.norm(p[:, 2:5] - prev[:, 2:5], axis=1),
                look,
                abs(look),
                prior.clip(-15, 15),
                abs(prior).clip(0, 15),
                (u * v).sum(1) / np.linalg.norm(u, axis=1).clip(1),
                p[:, 7],
            ]

        delta = bomb - loc[:, 2:5]
        bombgap = wrap(np.rad2deg(np.arctan2(delta[:, 1], delta[:, 0])) - loc[:, 5])
        spatial = np.c_[
            np.linalg.norm(delta, axis=1),
            abs(bombgap),
            np.sign(bombgap * gap[q]),
            np.linalg.norm(a[q, 2:5] - bomb, axis=1),
            allies.sum(1),
            (live & ~allies).sum(1),
            z["age"][q] / 64,
        ]
        records.append(
            (
                q,
                start + t,
                result,
                first,
                context(j, 1),
                context(j, 33),
                context(peer, 1),
                spatial,
                peer != j,
                abs(wrap(x[t[:, None] + np.arange(-17, 0), j[:, None], 5] - x[t - 17, j, 5, None])).max(1) < 1,
            )
        )
    q, t, res, lag, motion, older, wrong, spatial, distinct, held = (
        np.concatenate(v) for v in zip(*records, strict=True)
    )
    signed = np.sign(gap[q])
    baseline = np.c_[z["gun"][q], dist[q], abs(gap[q]), signed, b[q, 0], z["smoke"][q], z["j"][q] < 5]
    designs = dict(
        base=baseline,
        space=np.c_[baseline, spatial],
        motion=np.c_[baseline, motion],
        full=np.c_[baseline, spatial, motion],
        run=np.c_[baseline, spatial, motion[:, [0, 1, 6, 7]]],
        look=np.c_[baseline, spatial, motion[:, 2:6]],
        past=np.c_[baseline, spatial, motion[:, [0, 1, 4, 5, 6, 7]]],
        older=np.c_[baseline, spatial, older],
        wrong=np.c_[baseline, spatial, wrong],
    )
    return {key: z[key][q] for key in ("r", "i", "j", "gun")}, t, res, lag, designs, distinct, held


def main():
    d = development()[0]
    z, t, res, lag, designs, distinct, held = prepare(d)
    y = (res == 1).astype(float)
    r = z["r"]
    rows = []
    print("pairs", len(r), "rounds", len(np.unique(r)))
    for split, cv in g.clocks(d, dict(r=np.array([], int)), r):
        p = {}
        anyturn = {}
        direction = {}
        for k, v in designs.items():
            h = np.zeros(len(y))
            pa = np.zeros(len(y))
            pdirection = pa.copy()
            for tr, te in zip(*cv, strict=True):
                a, st = m.transform(v, tr)
                h[te] = m.expit(st(v[te]) @ m.logistic(a, y[tr], penalty=80))
                pa[te] = m.expit(st(v[te]) @ m.logistic(a, (res[tr] != 0).astype(float), penalty=80))
                sub = tr & (res != 0)
                aa, fun = m.transform(v, sub)
                pdirection[te] = m.expit(fun(v[te]) @ m.logistic(aa, y[sub], penalty=80))
            p[k] = h
            anyturn[k] = pa
            direction[k] = pdirection
        for name, mask in dict(all=r >= 0, shot=z["gun"], step=~z["gun"], peer=distinct, held=held).items():
            ids, reduce = plans(dict(r=r, t=t), mask)["round"]
            err = {k: reduce(((v - y) ** 2)[:, None]) for k, v in p.items()}
            for k, v in err.items():
                if k != "full":
                    g.summarize(
                        rows,
                        d.iloc[ids].reset_index(drop=True),
                        "brier",
                        split,
                        name,
                        k + "_vs_full",
                        ["toward"],
                        v,
                        err["full"],
                    )
            if split == "strict":
                print(name, len(ids), {k: round(float(v.mean()), 6) for k, v in err.items()})
            for panel, forecast, valid, label in (
                ("any", anyturn, mask, res != 0),
                ("direction", direction, mask & (res != 0), y),
            ):
                ii, agg = plans(dict(r=r, t=t), valid)["round"]
                ee = {k: agg(((v - label) ** 2)[:, None]) for k, v in forecast.items()}
                for k, v in ee.items():
                    if k != "full":
                        g.summarize(
                            rows,
                            d.iloc[ii].reset_index(drop=True),
                            panel,
                            split,
                            name,
                            k + "_vs_full",
                            [panel],
                            v,
                            ee["full"],
                        )
            if name in ("peer", "held"):
                continue
            h = p["full"]
            for cut in (0.25, 0.35, 0.45):
                q = np.flatnonzero(mask & (h >= cut))
                if not len(q):
                    continue
                q = q[np.lexsort((-h[q], t[q], r[q]))]
                q = q[np.unique(r[q], return_index=True)[1]]
                hit = q[y[q] > 0]
                rows.append(
                    dict(
                        panel="alert",
                        split=split,
                        scope=name,
                        design="full",
                        endpoint="toward",
                        cut=cut,
                        n=len(q),
                        eligible=len(ids),
                        hits=len(hit),
                        forecast=h[q].mean(),
                        observed=y[q].mean(),
                        median_s=np.median(lag[hit]) / 64 if len(hit) else np.nan,
                    )
                )
                if split == "strict" and cut == 0.35 and name != "all":
                    for grp in (hit, q[y[q] == 0]):
                        if not len(grp):
                            continue
                        j = grp[h[grp].argmax()]
                        rr = d.iloc[r[j]]
                        print(
                            name,
                            rr.demo,
                            rr["round"],
                            t[j],
                            slot(z["i"][j]),
                            slot(z["j"][j]),
                            h[j],
                            res[j],
                            lag[j] if res[j] else "none",
                        )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiteonsetstill.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
