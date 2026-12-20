"""All-hit fresh helper baseline, using the allrank16 pose and risk set.
Aim means the helper facing the shooter. Reverse aim is the shooter's
alignment with the helper. Ties receive fractional credit. Short follow-up
is defined from future round end, only a retrospective sensitivity analysis.
First is selected before partitioning by time remaining. Percentile intervals
resample all 16 scored series jointly, retaining repeated examples per series.
No independent confirmation. Conditional rates require ally-first damage.
"""

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts


def main():
    d = load_forecasts()[0]
    n = len(d)
    data = np.load(OUT / "allhit-local.npz")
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
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[row[events]]
    ids, series = np.unique(d.series.to_numpy()[row[events]], return_inverse=True)
    assert len(ids) == 16
    short = data["remaining"][events] < 32
    assert (first[response] <= data["remaining"][events][response]).all()
    x = frames[ev, 0, helper]
    y = frames[ev, 0, shooter[ev]]

    def aim(a, b):
        v = b[:, :3] - a[:, :3]
        v[:, 2] -= 19
        yaw, pitch = np.deg2rad(a[:, 3:5]).T
        axis = np.c_[np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)]
        return (v * axis).sum(1) / np.linalg.norm(v, axis=1).clip(min=1)

    scores = dict(
        nearest=-np.linalg.norm(x[:, :3] - frames[ev, 0, victim[ev], :3], axis=1),
        aim=aim(x, y),
        reverse_aim=aim(y, x),
        chance=np.zeros(len(ev)),
    )
    credit = {}
    for key, p in scores.items():
        picked = p == np.maximum.reduceat(p, start).repeat(pool[events].sum(1))
        right = picked & (out == first.repeat(pool[events].sum(1)))
        credit[key] = (
            response * np.add.reduceat(right.astype(float), start) / np.add.reduceat(picked.astype(float), start)
        )
    rows = []
    boot = np.random.default_rng(16).multinomial(16, np.full(16, 1 / 16), size=10000)

    def ci(u, w):
        top = boot @ np.bincount(series, weights=u, minlength=16)
        bottom = boot @ np.bincount(series, weights=w, minlength=16)
        good = bottom > 0
        return np.quantile(top[good] / bottom[good], [0.025, 0.975]) if good.any() else (np.nan, np.nan)

    for scope, mask in dict(all=events >= 0, new=~sampled, sampled=sampled).items():
        ix = np.flatnonzero(mask)
        order = ix[np.lexsort((victim[events[ix]], tick[events[ix]], rd[ix]))]
        earliest = order[np.unique(rd[order], return_index=True)[1]]
        for selection, sel in dict(all=ix, first=earliest).items():
            eligible = np.isin(np.arange(len(events)), sel)
            for span, sub in dict(all=eligible, short=short, full=~short).items():
                m = eligible & sub
                if not m.any():
                    continue
                obs = m & response
                low, high = ci(obs, m)
                for key, val in credit.items():
                    hit = val * m
                    lo, hi = ci(hit, obs)
                    dl, dh = ci((val - credit["nearest"]) * m, obs)
                    rows.append(
                        dict(
                            scope=scope,
                            selection=selection,
                            span=span,
                            rule=key,
                            opportunities=m.sum(),
                            rounds=np.unique(rd[m]).size,
                            events=obs.sum(),
                            event_rounds=np.unique(rd[obs]).size,
                            rate=obs.sum() / m.sum(),
                            rate_low=low,
                            rate_high=high,
                            correct=hit.sum(),
                            conditional=val[obs].mean() if obs.any() else np.nan,
                            low=lo,
                            high=hi,
                            vs_nearest_low=dl,
                            vs_nearest_high=dh,
                        )
                    )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "allshort.csv", index=False)
    print(table.query("scope=='new'").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
