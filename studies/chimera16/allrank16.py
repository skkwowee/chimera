"""Transfer old sampled responder ranking to additional development injuries.
Fit only legacy helper rows, excluding held series and optionally held map.
Use 1..8 / 17..24 tick training poses versus 1 / 17 tick test poses.
Candidate pool fixed at tick -1. All living nonvictim allies must be fresh.
First means first eligible injury per round within scope before score filtering.
Subsequent firearm events decide the race only. Static rays omit utility.
New hits can share bursts and rounds with old hits. No independent validation.
"""

import numpy as np
import pandas as pd
from forkangle16 import Angles
from history16 import OUT, development, folds, load_forecasts
from impacthelper16 import candidates
from impactoccur16 import fit
from sight16 import clear


def inputs(point, attacker, victim):
    a = point[:, :3].copy()
    b = attacker[:, :3].copy()
    a[:, 2] += 64
    b[:, 2] += 45
    dist = np.linalg.norm(b - a, axis=1)
    assist = np.linalg.norm(point[:, :3] - victim[:, :3], axis=1)
    yaw, pitch = np.deg2rad(point[:, 3:5]).T
    axis = np.c_[np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)]
    cosine = ((b - a) * axis).sum(1) / dist.clip(min=1)
    aim = np.exp(-np.degrees(np.arccos(cosine.clip(-1, 1))) / 10)
    return a, b, np.c_[np.exp(-dist / 800), np.exp(-assist / 800), aim, cosine]


def main():
    data = np.load(OUT / "allhit-local.npz")
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    r, j, idx, k, _, hit, _, _ = candidates(d, h)
    e = r[idx]
    v = j[idx]
    age, src = np.load(OUT / "retaliate-local.npz")["event"][e, v, :2].T
    pose = np.load(OUT / "poseprior-local.npy", mmap_mode="r")
    row, victim, shooter, tick = [data[key].astype(int) for key in ("r", "j", "i", "tick")]
    assert ((row >= 0) & (row < n) & (victim // 5 != shooter // 5)).all()
    frames = data["pose"]
    slots = np.arange(10)
    pool = (frames[:, 0, :, 5] > 0) & (slots != victim[:, None]) & (slots // 5 == victim[:, None] // 5)
    valid_pose = ((frames[:, :, :, 5] > 0) | ~pool[:, None, :]).all((1, 2))
    valid_pose &= (frames[np.arange(len(row)), :, victim, 5] > 0).all(1)
    valid_pose &= (frames[np.arange(len(row)), :, shooter, 5] > 0).all(1)
    print("Multiple candidates without both poses", ((pool.sum(1) >= 2) & ~valid_pose).sum())
    take = valid_pose & (pool.sum(1) >= 2) & (~pool | data["fresh"].astype(bool)).all(1)
    ev, helper = np.where(pool & take[:, None])
    events, start = np.unique(ev, return_index=True)
    assert len(events) == take.sum()
    out = data["reply"][ev, helper]
    inc = data["incoming"][ev, helper]
    assert ((out >= 1) & (out <= 33) & (inc >= 1) & (inc <= 33)).all()
    first = np.minimum.reduceat(out, start)
    response = first < np.minimum.reduceat(inc, start)
    sampled = data["sampled"][events].astype(bool)
    rr = row[ev]
    both = np.r_[e, rr]
    features = {}
    for step in [0, 1]:
        t = 15 - age // 8 - 2 * step
        args = [
            np.concatenate([pose[e, t, a, :6], frames[ev, step, b, :6]])
            for a, b in [(k, helper), (src, shooter[ev]), (v, victim[ev])]
        ]
        assert all(np.isfinite(x).all() for x in args)
        features[step] = inputs(*args)
    rays = np.zeros((2, len(both)), bool)
    for name, ix in d.iloc[both].groupby("map").indices.items():
        mesh = Angles(name, None)
        for step, (a, b, _) in features.items():
            rays[step, ix] = clear(mesh.scene, a[ix], b[ix])
    x = {}
    for step, (_, _, f) in features.items():
        x[f"pose{1 + 16 * step}"] = f
        x[f"ray{1 + 16 * step}"] = np.c_[f, rays[step], rays[step] * f[:, 2]]
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[row[events]]
    rows = []
    for split in ["teams", "maps"]:
        pred = {key: np.full(len(rr), np.nan) for key in x}
        for _, _, tr, te in folds(d, split == "maps"):
            a = np.flatnonzero(np.isin(e, tr))
            b = np.flatnonzero(np.isin(rr, te))
            if not len(b):
                continue
            assert not set(d.series.iloc[e[a]]) & set(d.series.iloc[rr[b]])
            for key, z in x.items():
                assert np.isnan(pred[key][b]).all()
                pred[key][b] = fit(z, hit, a, len(e) + b)
        # Fixed ranking controls. Distance-to-victim proxy is monotonically decreasing.
        pred["nearest"] = features[0][2][len(e) :, 1]
        pred["clear_then_aim"] = rays[0, len(e) :].astype(float) * 2 + features[0][2][len(e) :, 3] + 1
        for key, p in pred.items():
            assert np.isfinite(p).all()
            best = np.lexsort((helper, -p, ev))[start]
            good = response & (out[best] == first)
            rule = key in ("nearest", "clear_then_aim")
            short = data["remaining"][events] < 32
            for scope, mask in dict(
                new=~sampled, sampled=sampled, all=events >= 0, short=short, full_new=~short & ~sampled
            ).items():
                ix = np.flatnonzero(mask)
                order = ix[np.lexsort((victim[events[ix]], tick[events[ix]], rd[ix]))]
                earliest = order[np.unique(rd[order], return_index=True)[1]]
                for selection, sel in dict(all=ix, first=earliest).items():
                    for level in [0] if rule else [0, 0.1, 0.2]:
                        calls = sel[p[best[sel]] >= level]
                        if not len(calls):
                            continue
                        ok = calls[good[calls]]
                        rows.append(
                            dict(
                                split=split,
                                model=key,
                                scope=scope,
                                selection=selection,
                                threshold=level,
                                eligible=len(sel),
                                calls=len(calls),
                                rounds=np.unique(rd[calls]).size,
                                series=d.series.iloc[row[events[calls]]].nunique(),
                                events=response[calls].sum(),
                                correct=len(ok),
                                misses=len(calls) - len(ok),
                                precision=len(ok) / len(calls),
                                score=p[best[calls]].mean() if not rule else np.nan,
                                distinct_replies=len(
                                    set(
                                        zip(rd[ok], tick[events[ok]] + first[ok], helper[best[ok]], shooter[events[ok]])
                                    )
                                ),
                                lead=np.median(first[ok]) / 64 if len(ok) else np.nan,
                            )
                        )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "allrank.csv", index=False)
    print(table.query("scope=='new' and threshold==0").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
