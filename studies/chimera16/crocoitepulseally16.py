"""Predict ally firearm damage on ticks +17 to +128 after a nonfatal hit.

Keep both duelists alive through +16, score every other living teammate
of the victim. Shots from +1 to +16 are new if no own shot over -31..0,
otherwise continuing. They need not be directed at the shooter. The
wrong control substitutes the living teammate of the shooter nearest
in range to each candidate's actual shooter range, when possible. The
close subset requires a substitute within 250 units of range. No sound
propagation or player knowledge inferred. Equal players, hits, rounds.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from crocoiteonsetscore16 import at, development, e, events, g, m, plans, rays, sample, wrap
from crocoitepulserays16 import refresh


def prepare(z):
    b, h, a = [at(z, k) for k in (-1, 8, 16)]
    q = np.arange(len(a))
    i, j = z["i"], z["j"]
    count = events(z)
    live = z["live"] & (count("dead", -1, 16) == 0) & (a[:, :, 5] > 0)
    active = (z["dmg"] < b[q, j, 5]) & live[q, i] & live[q, j]
    slot = np.arange(10)
    ally = active[:, None] & live & (slot // 5 == j[:, None] // 5) & (slot != j[:, None])
    r, u = np.where(ally)
    pair = (100 * z["r"][:, None].astype(np.int64) + 10 * slot + i[:, None]) * 10**7 + z["t"][:, None]
    outcome = (count("pair", 16, 128, pair) > 0).astype(float)
    before = count("shot", -32, 0)
    fired = count("shot", 0, 16)
    steps = count("step", -16, 16)
    new = (fired > 0) & (before == 0)
    cont = (fired > 0) & (before > 0)
    fresh = refresh(z)
    vis = [rays(z)[:, 2], fresh[:, 0], fresh[:, 1]]
    angles = [degrees(x) for x in (b, h, a)]
    dist = np.linalg.norm(a[r, :, :3] - a[r, u, None, :3], axis=2)
    delta = abs(dist - dist[np.arange(len(r)), i[r], None])
    eligible = live[r] & (slot // 5 == i[r, None] // 5) & (slot != i[r, None])
    wrong = np.where(eligible, np.where(np.isfinite(delta), delta, 1e6), np.inf).argmin(1)
    wrong = np.where(eligible.any(1), wrong, i[r])
    close = np.zeros_like(ally)
    close[r, u] = (wrong != i[r]) & (delta[np.arange(len(r)), wrong] <= 250)
    base = np.c_[
        a[r, u, 5],
        a[r, u, 7],
        a[r, u, 8].clip(0, 30),
        a[r, u, 9],
        a[r, u, 14] > 0,
        before[r, u],
        steps[r, u],
        count("take", -16, 16)[r, u],
        np.exp(-np.linalg.norm(a[r, u, :3] - a[r, j[r], :3], axis=1) / 600),
        z["dmg"][r],
        ally.sum(1)[r],
        u < 5,
    ]
    shot = np.c_[fired[r, u], new[r, u], cont[r, u]]

    def features(s):
        def geometry(x, k):
            d = x[r, s, :3] - x[r, u, :3]
            reach = np.exp(-np.linalg.norm(d, axis=1) / 850)
            aim = np.exp(-angles[k][r, u, s] / 18)
            facing = np.exp(-angles[k][r, s, u] / 18)
            clear = vis[k][r, u, s, 0]
            seen = aim * clear
            return np.c_[reach, aim, facing], np.c_[
                clear, vis[k][r, u, s, 1], seen, seen * reach, seen * (x[r, u, 14] == 0), facing * clear
            ]

        geo, line = geometry(a, 2)
        old, past = geometry(b, 0)
        middle, midline = geometry(h, 1)
        move = np.c_[
            np.linalg.norm(a[r, u, :3] - b[r, u, :3], axis=1),
            abs(wrap(a[r, u, 3] - b[r, u, 3])).clip(0, 90),
            np.linalg.norm(a[r, s, :3] - b[r, s, :3], axis=1),
        ]
        sounds = np.c_[fired[r, s], steps[r, s], before[r, s]]
        state = np.c_[base, a[r, s, 5], a[r, s, 7], a[r, s, 14] > 0]
        return dict(
            full=np.c_[state, shot, geo, line, move, sounds],
            stale=np.c_[state, shot, old, past, move, sounds],
            sequence=np.c_[state, shot, geo, line, move, sounds, old, past, middle, midline],
            still=np.c_[state, shot, geo, line, sounds],
            blind=np.c_[state, shot, geo, move, sounds],
            mute=np.c_[state, shot, geo, line, move],
            noshot=np.c_[state, geo, line, move, sounds],
        )

    arms = features(i[r])
    arms["wrong"] = features(wrong)["full"]
    masks = dict(all=ally, new=ally & new, continuing=ally & cont, silent=ally & (fired == 0), close=close)
    return arms, masks, outcome


def main():
    d, z = development()[0], sample()
    arms, masks, outcome = prepare(z)
    r, u = np.where(masks["all"])
    y = outcome[r, u]
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        preds = {}
        for name, x in arms.items():
            p = np.zeros_like(outcome)
            for tr, te in zip(*cv, strict=True):
                train, test = tr[r], te[r]
                a, st = m.transform(x, train)
                p[r[test], u[test]] = m.expit(st(x[test]) @ m.logistic(a, y[train], penalty=65))
            preds[name] = p
        for scope, mask in masks.items():
            if not mask.any():
                continue
            rr, reduce = plans(z, mask.any(1))["round"]
            size = mask.sum(1).clip(1)[:, None]
            avg = {k: reduce((((p - outcome) ** 2) * mask).sum(1, keepdims=True) / size) for k, p in preds.items()}
            for name, v in avg.items():
                if name != "full":
                    g.summarize(
                        rows,
                        d.iloc[rr].reset_index(drop=True),
                        "ally",
                        split,
                        scope,
                        name + "_vs_full",
                        ["brier"],
                        v,
                        avg["full"],
                    )
            p = preds["full"]
            rates = reduce(np.c_[(outcome * mask).sum(1), (p * mask).sum(1)] / size).mean(0)
            rows.append(
                dict(
                    panel="rate",
                    split=split,
                    scope=scope,
                    design="full",
                    n=len(rr),
                    candidates=int(mask.sum()),
                    observed=rates[0],
                    forecast=rates[1],
                )
            )
            if split == "strict" or scope == "all":
                print(
                    split,
                    scope,
                    len(rr),
                    rates.round(5),
                    {k: round(float(v.mean()), 6) for k, v in avg.items()},
                    flush=True,
                )
            for cut in (0.3, 0.5):
                v = np.where(mask, p, -1)
                ids = e.first_crossing(z, v.max(1), cut)
                if not len(ids):
                    continue
                top = v[ids].argmax(1)
                hit = outcome[ids, top]
                rows.append(
                    dict(
                        panel="alert",
                        split=split,
                        scope=scope,
                        design="full",
                        cut=cut,
                        n=len(ids),
                        eligible=len(rr),
                        hits=hit.sum(),
                        forecast=v[ids, top].mean(),
                        observed=hit.mean(),
                    )
                )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitepulseally.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
