"""Compare two listeners at the first shot, before any selection on later fire."""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from mutual16 import I, J


def links(h):
    g = np.load(OUT / "burstpose-local.npy")
    reply = np.load(OUT / "burstreply-local.npy")
    fine = np.load(OUT / "finepose-local.npy", mmap_mode="r")
    view = np.load(OUT / "pastview-local.npz")["possible"]
    wall = np.load(OUT / "sightpast-local.npy", mmap_mode="r")
    r, e = np.where(g[:, I, 0] > 0)
    i, j = I[e], J[e]
    z = g[r, i]
    age = z[:, 0].astype(int) - 1
    assert ((age >= 64) & (age <= 95)).all()
    t = 15 - age // 8
    src = fine[r, t, i]
    dst = fine[r, t, j]
    prev = fine[r, t - 1, j]
    ok = (src[:, 5] > 0) & (dst[:, 5] > 0) & (prev[:, 5] > 0)
    delta = dst[:, :3] - z[:, 1:4]
    delta[:, 2] += 45 - 14 * h[r, 12 + t // 4, j, 11]
    dist = np.linalg.norm(delta, axis=1)
    unit = delta / dist.clip(min=1)[:, None]

    def error(pitch, yaw):
        p, y = np.deg2rad(pitch), np.deg2rad(yaw)
        f = np.c_[np.cos(y) * np.cos(p), np.sin(y) * np.cos(p), -np.sin(p)]
        return np.degrees(np.arccos((f * unit).sum(1).clip(-1, 1)))

    angle = error(z[:, 4], z[:, 5])
    mirror = error(2 * src[:, 4] - z[:, 4], 2 * src[:, 3] - z[:, 5])
    prior = error(src[:, 4], src[:, 3])
    bearing = np.degrees(np.arctan2(-delta[:, 1], -delta[:, 0]))
    aim = abs((bearing - dst[:, 3] + 180) % 360 - 180)
    speed = 8 * np.linalg.norm(dst[:, :2] - prev[:, :2], axis=1)
    after, before, same, back, hit = reply[r, i, j].T
    assert (after <= 64).all() and (back <= 64).all() and (hit <= 65).all()
    return pd.DataFrame(
        dict(
            r=r,
            e=e,
            i=i,
            j=j,
            age=age,
            event=r * 10 + i,
            ok=ok,
            dist=dist,
            angle=angle,
            mirror=mirror,
            prior=prior,
            aim=aim,
            speed=speed,
            seen=view[r, 4 + t // 4, j, i],
            blocked=~wall[r, 4 + t // 4, j, i].any(1),
            after=after,
            before=before,
            same=same,
            back=back,
            hit=hit,
        )
    )


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    f = links(h)
    f = f[f.ok & (f.dist <= 2000)].copy()
    f["series"] = d.series.to_numpy()[f.r]
    f["recent"] = f.before > 0
    rows = []
    for test in ["angle", "mirror", "prior"]:
        a = f[f[test] <= 5]
        b = f[(f[test] > 10) & (f[test] <= 90)]
        z = a.merge(b, on=["event", "blocked", "seen", "recent"], suffixes=("_a", "_b"))
        dif = np.column_stack([abs(z[k + "_a"] - z[k + "_b"]) for k in ("dist", "aim", "speed")]) / [500, 45, 80]
        z["cost"] = (dif**2).sum(1)
        z = z[dif.max(1) <= 1].sort_values("cost").drop_duplicates("event")
        for group, m in dict(
            all=z.event >= 0,
            quiet=~z.recent,
            blocked=z.blocked,
            scored=z.r_a < n,
            extra=z.r_a >= n,
            no_initial_hit=(z.hit_a != 1) & (z.hit_b != 1),
            quiet_unhit=~z.recent & (z.hit_a == 0) & (z.hit_b == 0),
            delayed=(~z.recent)
            & (z.same_a == 0)
            & (z.same_b == 0)
            & ~z.after_a.between(1, 6)
            & ~z.after_b.between(1, 6)
            & (z.hit_a == 0)
            & (z.hit_b == 0),
        ).items():
            q = z[m]
            if q.empty:
                continue
            for arm in ("a", "b"):
                post = q["after_" + arm]
                pre = q["before_" + arm]
                rows.append(
                    dict(
                        test=test,
                        group=group,
                        arm=arm,
                        pairs=len(q),
                        series=q.series_a.nunique(),
                        previous=(pre > 0).mean(),
                        prior6=((pre > 0) & (pre <= 6)).mean(),
                        same=q["same_" + arm].mean(),
                        first6=((post > 0) & (post <= 6)).mean(),
                        first7_16=((post > 6) & (post <= 16)).mean(),
                        first17_32=((post > 16) & (post <= 32)).mean(),
                        first33_64=(post > 32).mean(),
                        any_fire=(post > 0).mean(),
                        dealt=(q["back_" + arm] > 0).mean(),
                        taken=(q["hit_" + arm] > 0).mean(),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "bursttime.csv", index=False)


if __name__ == "__main__":
    main()
