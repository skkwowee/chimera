"""Among surviving latest-hit killers, compare damage after cutoff.
Retreat is radial movement away from the pre-kill victim location.
Continuing fire includes misses but excludes later opposing hits by
construction of spraypast. No misses are attributed to a specific target.
"""

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts
from scipy.optimize import linear_sum_assignment


def match(a, b, tight=False):
    cols = ["age", "near", "aim", "pre", "speed", "hp", "range", "enemies"]
    scale = [24, 400, 60, 80, 110, 60, 650, 2] if tight else [40, 600, 100, 140, 180, 80, 1000, 3]
    z = (a[cols].to_numpy()[:, None] - b[cols].to_numpy()) / scale
    ok = (abs(z) <= 1).all(2)
    for name in ["ct", "rifle"]:
        ok &= a[name].to_numpy()[:, None] == b[name].to_numpy()
    ok &= a.roundid.to_numpy()[:, None] != b.roundid.to_numpy()
    i, j = linear_sum_assignment(np.where(ok, (z * z).sum(2), 1e6))
    keep = ok[i, j]
    return a.iloc[i[keep]], b.iloc[j[keep]]


def main():
    d = load_forecasts()[0]
    n = len(d)
    pose = np.load(OUT / "finepose-local.npy", mmap_mode="r")[:n]
    past = np.load(OUT / "spraypast-local.npy", mmap_mode="r")[:n]
    fire = np.load(OUT / "fireclock-local.npz")["age"][:n]
    r, i = np.where((past[..., 3] > 0) & (pose[:, -1, :, 5] > 0))
    lag, j, rifle, _ = past[r, i].T
    age = lag - 1
    p = 15 - age // 8
    q = 16 - age // 8
    valid = (age >= 24) & (p >= 2) & (pose[r, p, j, 5] > 0)
    r, i, j, age, p, q, rifle = [z[valid] for z in (r, i, j, age, p, q, rifle)]
    victim = pose[r, p, j, :2]

    def delta(a, b):
        x, y = pose[r, a, i, :2], pose[r, b, i, :2]
        interval = (b - a) / 8
        return (np.linalg.norm(y - victim, axis=1) - np.linalg.norm(x - victim, axis=1)) / interval, np.linalg.norm(
            y - x, axis=1
        ) / interval

    pre, speed = delta(p - 2, p)
    post, _ = delta(q, 16)
    pos = pose[r, p, i, :3]
    oth = pose[r, p]
    enemy = (np.arange(10) // 5 != i[:, None] // 5) & (np.arange(10) != j[:, None]) & (oth[..., 5] > 0)
    gap = pos[:, None] - oth[:, :, :3]
    dist = np.linalg.norm(gap, axis=2)
    angle = abs((np.rad2deg(np.arctan2(gap[..., 1], gap[..., 0])) - oth[..., 3] + 180) % 360 - 180)
    nearest = np.where(enemy, dist, np.inf).argmin(1)
    hurt = np.load(OUT / "hurttype-local.npy", mmap_mode="r")[r, :, i, 0]
    first = np.where((hurt > 0) & enemy, hurt, 193).min(1)
    f = pd.DataFrame(
        dict(
            window=r,
            series=d.series.to_numpy()[r],
            roundid=d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r],
            ct=i >= 5,
            rifle=rifle,
            age=age,
            follow=age - fire[r, i],
            pre=pre,
            post=post,
            speed=speed,
            hp=pose[r, p, i, 5],
            range=dist[np.arange(len(r)), j],
            near=dist[np.arange(len(r)), nearest],
            aim=angle[np.arange(len(r)), nearest],
            enemies=enemy.sum(1),
            hit=first <= 192,
            early=first <= 64,
        )
    )
    f = f[(f.enemies > 0) & (f.speed < 500) & (f.follow >= 0) & (f.follow <= f.age)]
    rows = []
    for label, g, grace in [
        ("all", f, 8),
        ("strict", f, 0),
        ("rifle", f[f.rifle == 1], 8),
        ("rifle16", f[(f.rifle == 1) & (f.age >= 32)], 16),
        ("rifle24", f[(f.rifle == 1) & (f.age >= 40)], 24),
        ("near", f[f.near <= 1000], 8),
        ("recent", f[f.age <= 64], 8),
    ]:
        stop = g.follow <= grace
        back = g.post >= 40
        for name, x, y in [
            ("both_vs_fire", stop & back, ~stop),
            ("both_vs_fire_hold", stop & back, ~stop & ~back),
            ("stop", stop, ~stop),
            ("back_among_stopped", stop & back, stop & ~back),
            ("back", back, ~back),
        ]:
            a, b = g[x], g[y]
            for m, (left, right) in [("raw", (a, b)), ("matched", match(a, b)), ("tight", match(a, b, True))]:
                for arm, z in [("action", left), ("control", right)]:
                    if z.empty:
                        continue
                    rows.append(
                        dict(
                            scope=label,
                            contrast=name,
                            method=m,
                            arm=arm,
                            n=len(z),
                            series=z.series.nunique(),
                            hits=z.hit.sum(),
                            rate=z.hit.mean(),
                            rate1=z.early.mean(),
                            **{
                                c: z[c].mean()
                                for c in [
                                    "age",
                                    "near",
                                    "aim",
                                    "pre",
                                    "speed",
                                    "hp",
                                    "range",
                                    "enemies",
                                    "post",
                                    "follow",
                                ]
                            },
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "backoff.csv", index=False)
    print(out[(out.scope == "all") & (out.method != "raw")].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
