"""Which teammate delivers firearm damage to the reported shooter by +128?

Development only. Score teammates alive at -1, excluding the victim.
No required survival or intervening death. Event histories stop at -1.
Direct fits know victim and damage. The graph omits damage. Wrong
rotates only the shooter among living opponents where possible. Sound
features are demo event counts weighted by range at -1, not audibility.
Mute removes source gunfire and steps, keeping the candidate's own history.
Blind removes rays and smoke but retains range and angle. Still removes
kinematics, retaining event history. Stale swaps only line and aim/range
features for -16 estimates. Fit per teammate. Score per teammate then
injury then round. Selection uses the largest probability per injury,
lowest slot on ties. Responders conditions on observed support with
at least two candidates and only evaluates retrospective selection. Hits need not be intentional responses or trades.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from crocoiteonsetnet16 import rotate
from crocoiteonsetscore16 import at, data, e, events, g, m, plans, rays, targets, wrap


def prepare(z):
    a, b = at(z, -1), at(z, -16)
    q = np.arange(len(a))
    i, j = z["i"], z["j"]
    ally = z["live"] & (np.arange(10) // 5 == j[:, None] // 5) & (np.arange(10) != j[:, None])
    r, u = np.where(ally)
    count = events(z)
    vis = rays(z)
    shots = count("shot", -33, -1)
    steps = count("step", -33, -1)
    recent = count("take", -33, -1)
    delta = a[r, u, :3] - b[r, u, :3]
    spin = abs(wrap(a[r, u, 3] - b[r, u, 3])).clip(0, 90)
    near = np.linalg.norm(a[r, u, :3] - a[r, j[r], :3], axis=1)
    base = np.c_[
        a[r, u, 5],
        a[r, u, 7],
        a[r, u, 8].clip(0, 30),
        a[r, u, 9],
        a[r, u, 14] > 0,
        shots[r, u],
        steps[r, u],
        recent[r, u],
        np.exp(-near / 600),
        z["dmg"][r],
        z["dmg"][r] >= a[r, j[r], 5],
        ally.sum(1)[r],
        u < 5,
    ]
    now, prior = degrees(a), degrees(b)

    def features(source):
        s = source[r]

        def geometry(x, ang, h):
            d = x[r, s, :3] - x[r, u, :3]
            radius = np.linalg.norm(d, axis=1).clip(1)
            reach = np.exp(-radius / 850)
            aim = np.exp(-ang[r, u, s] / 18)
            facing = np.exp(-ang[r, s, u] / 18)
            clear = vis[r, h, u, s, 0]
            seen = aim * clear
            sight = np.c_[clear, vis[r, h, u, s, 1], seen, seen * reach, seen * (x[r, u, 14] == 0), facing * clear]
            return np.c_[reach, aim, facing], sight, d / radius[:, None]

        geo, line, direction = geometry(a, now, 2)
        old, past, _ = geometry(b, prior, 1)
        state = np.c_[base, a[r, s, 5], a[r, s, 7], a[r, s, 14] > 0]
        movement = np.c_[
            np.linalg.norm(delta, axis=1),
            spin,
            (direction * delta).sum(1),
            np.linalg.norm(a[r, s, :3] - b[r, s, :3], axis=1),
        ]
        sounds = np.c_[shots[r, s], steps[r, s], shots[r, s] * geo[:, 0], steps[r, s] * geo[:, 0]]
        return dict(
            full=np.c_[state, geo, line, movement, sounds],
            blind=np.c_[state, geo, movement, sounds],
            mute=np.c_[state, geo, line, movement],
            still=np.c_[state, geo, line, sounds],
            stale=np.c_[state, old, past, movement, sounds],
        )

    x = features(i)
    wrong = rotate(z["live"])[q, i]
    x["wrong"] = features(wrong)["full"]
    return ally, x, wrong != i, vis[q, :, :, i, 0].any(1), shots


def main():
    d, z, bank = data()
    ally, x, changed, open_line, shots = prepare(z)
    r, u = np.where(ally)
    outcome = targets(z)[0][:, :, 4].astype(float)
    y = outcome[r, u]
    masks = dict(
        all=ally,
        choice=ally & (ally.sum(1) >= 2)[:, None] & changed[:, None],
        fresh=ally & (shots == 0),
        offline=ally & ~open_line,
        responders=ally & (ally.sum(1) >= 2)[:, None] & ((ally & (outcome > 0)).any(1))[:, None],
    )
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        pred = {"graph": bank[split + "_full"][:, :, 4]}
        for name, v in x.items():
            p = np.zeros_like(outcome)
            for tr, te in zip(*cv, strict=True):
                h, t = tr[r], te[r]
                train, st = m.transform(v, h)
                coef = m.logistic(train, y[h], penalty=65)
                p[r[t], u[t]] = m.expit(st(v[t]) @ coef)
            pred[name] = p
        for scope, mask in masks.items():
            rr, reduce = plans(z, mask.any(1))["round"]
            avg = {}
            for k, p in pred.items():
                top = np.where(mask, p, -1).argmax(1)
                hit = outcome[np.arange(len(p)), top]
                avg[k] = reduce(np.c_[(((p - outcome) ** 2) * mask).sum(1) / mask.sum(1).clip(1), 1 - hit])
            start = int(scope == "responders")
            for k, v in avg.items():
                if k != "full":
                    g.summarize(
                        rows,
                        d.iloc[rr].reset_index(drop=True),
                        "counter",
                        split,
                        scope,
                        k + "_vs_full",
                        ["brier", "top_miss"][start:],
                        v[:, start:],
                        avg["full"][:, start:],
                    )
            if scope == "all":
                print(split, len(rr), {k: v.mean(0).round(6).tolist() for k, v in avg.items()}, flush=True)
            if scope in ("all", "fresh"):
                for cut in (0.15, 0.30, 0.50):
                    p = np.where(mask, pred["full"], -1)
                    ids = e.first_crossing(z, p.max(1), cut)
                    if not len(ids):
                        continue
                    top = p[ids].argmax(1)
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
                            forecast=p[ids, top].mean(),
                            observed=hit.mean(),
                        )
                    )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiterolecounter.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
