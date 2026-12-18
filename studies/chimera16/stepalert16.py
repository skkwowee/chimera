"""Retrospective help after unique first gun hit, conditional on future victim and shooter.

All cue and movement measures end at the forecast. Select the nearest living
teammate to the victim at cutoff. A reply requires hitting the actual attacker.
Failure includes helper deaths and round ends. No listener receipts are available.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts


def observations():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    times = np.load(OUT / "hurttype-local.npy", mmap_mode="r")[..., 0]
    times = np.where(times > 0, times, 999)
    first = times.min((1, 2))
    earliest = times == first[:, None, None]
    r, i, j = np.where(earliest & ((first <= 128) & (earliest.sum((1, 2)) == 1))[:, None, None])
    assert (r < n).sum() == 2081
    x = h[r, -1]
    s = np.arange(10)
    ally = (x[:, :, 5] > 0) & (s // 5 == j[:, None] // 5) & (s != j[:, None])
    dist = np.linalg.norm(x[:, :, :3] - h[r, -1, j, None, :3], axis=2)
    k = np.where(ally, dist, np.inf).argmin(1)
    good = ally.any(1)
    r, i, j, k = (v[good] for v in (r, i, j, k))
    reply = times[r, k, i] - first[r]
    assert (reply > 0).all()
    xyz = h[r, -5:, k, :3]
    src = h[r, -5:, i, :3]
    victim = h[r, -1, j, :3]
    steps = np.load(OUT / "demosound-local.npz")["events"][r, -4:, i, 1]
    gun = np.load(OUT / "fireclock-local.npz")["counts"]
    view = np.load(OUT / "pastview-local.npz")["possible"]
    lag = steps[:, :, 1:2] / 32
    position = xyz[:, 1:] * (1 - lag) + xyz[:, :-1] * lag
    inside = (steps[:, :, 0] > 0) & (np.linalg.norm(position - steps[:, :, 3:], axis=2) <= steps[:, :, 2])
    sep = np.linalg.norm(xyz - src, axis=2)
    speed = np.linalg.norm(np.diff(src[:, :, :2], axis=1), axis=2)
    moving = ((speed > 70) & (sep[:, 1:] <= 1000)).any(1)
    seen = view[r, -5:, k, i].any(1)
    fired = gun[r, :, k].any(1) | gun[r, :, i].any(1)
    yaw = h[r, -1, k, 3]
    bearing = np.rad2deg(np.arctan2(src[:, -1, 1] - xyz[:, -1, 1], src[:, -1, 0] - xyz[:, -1, 0]))
    return pd.DataFrame(
        dict(
            scored=r < n,
            series=d.series.to_numpy()[r],
            rnd=d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r],
            step=inside.any(1),
            move=moving,
            near=sep.min(1) <= 1000,
            seen=seen,
            fired=fired,
            range=sep[:, -1],
            support=np.linalg.norm(xyz[:, -1] - victim, axis=1),
            aim=np.abs((bearing - yaw + 180) % 360 - 180),
            speed=speed.max(1),
            delay=first[r],
            reply=reply,
        )
    )


def matched(f):
    # One pair per round. Condition on hit delay but never on reply.
    a, b = f[f.step], f[~f.step]

    def gap(key):
        return abs(a[key].to_numpy()[:, None] - b[key].to_numpy())

    def same(key):
        return a[key].to_numpy()[:, None] == b[key].to_numpy()

    valid = same("seen") & same("fired") & same("move") & ~same("rnd")
    cost = np.zeros_like(valid, dtype=float)
    for key, scale in [("range", 220), ("support", 220), ("aim", 30), ("speed", 55), ("delay", 40)]:
        delta = gap(key) / scale
        valid &= delta <= 1
        cost += delta
    i, j = np.where(valid)
    pairs = []
    used = set()
    for t in np.argsort(cost[i, j], kind="stable"):
        x, y = a.iloc[i[t]].rnd, b.iloc[j[t]].rnd
        if x in used or y in used:
            continue
        used.update([x, y])
        pairs.append((i[t], j[t]))
    if not pairs:
        return f.iloc[:0]
    p, q = np.array(pairs).T
    return pd.concat([a.iloc[p], b.iloc[q]])


def main():
    f = observations()
    rows = []
    for name, g in [("scored", f[f.scored]), ("extra", f[~f.scored])]:
        for key, u in [
            ("all", g),
            ("near", g[g.near]),
            ("moving", g[g.move]),
            ("hidden_quiet", g[g.near & ~g.seen & ~g.fired]),
            ("matched", matched(g)),
        ]:
            for step, p in u.groupby("step"):
                v = p[p.reply <= 64]
                rows.append(
                    dict(
                        group=name,
                        scope=key,
                        step=step,
                        windows=len(p),
                        rounds=p.rnd.nunique(),
                        series=p.series.nunique(),
                        range=p.range.mean(),
                        support=p.support.mean(),
                        move=p.move.mean(),
                        by6=(p.reply <= 6).sum(),
                        by16=(p.reply <= 16).sum(),
                        by32=(p.reply <= 32).sum(),
                        by64=len(v),
                        rate=len(v) / len(p),
                        late=p.reply.between(7, 64).mean(),
                        median=v.reply.median(),
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "stepalert.csv", index=False)
    print(
        out[["group", "scope", "step", "windows", "range", "by32", "by64", "rate", "late", "median"]]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
