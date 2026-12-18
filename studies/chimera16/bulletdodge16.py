"""Latest pre-cutoff shot heading and opponent responses, no impact assumption.
Use opposing listeners with no HP loss over three surrounding half-second
bins. Motion compares 250ms on either side excluding the shot interval.
For discharge and actual damage to shooter compare entire adjacent bins
excluding the shot bin. Listener firing may be at any target.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

OUT = Path("outputs/chimera16")


def data():
    base = OUT.parent / "chimera12"
    scored = pd.read_csv(base / "rows.csv")
    d = pd.concat([scored, pd.read_csv(base / "extra/rows.csv")], ignore_index=True)
    z = np.load(OUT / "finepose-local.npy", mmap_mode="r")
    g = np.load(OUT / "bulletpose-local.npy")
    fire = np.load(OUT / "fireclock-local.npz")
    lag = g[..., 0].astype(int) - 1
    valid = (lag >= 32) & (lag < 96) & (lag == fire["age"])
    opp = np.arange(10)[:, None] // 5 != np.arange(10) // 5
    r, i, j = np.where(valid[:, :, None] & opp)
    a = g[r, i]
    age = lag[r, i]
    t = 3 - age // 32
    p = 15 - age // 8
    b = p + 1
    frac = (1 - age % 8 / 8)[:, None]
    target = z[r, p, j, :3] * (1 - frac) + z[r, b, j, :3] * frac
    delta = target - a[:, 1:4]
    delta[:, 2] += 45
    dist = np.linalg.norm(delta, axis=1)
    pitch, yaw = np.deg2rad(a[:, 4]), np.deg2rad(a[:, 5])
    direction = np.c_[np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), -np.sin(pitch)]
    err = np.degrees(np.arccos(((delta * direction).sum(1) / dist.clip(min=1)).clip(-1, 1)))
    unit = delta[:, :2] / np.linalg.norm(delta[:, :2], axis=1, keepdims=True).clip(min=1)

    def movement(k):
        v = (z[r, k, j, :2] - z[r, k - 2, j, :2]) * 4
        speed = np.linalg.norm(v, axis=1)
        radial = (unit * v).sum(1)
        lateral = abs(v[:, 0] * unit[:, 1] - v[:, 1] * unit[:, 0])
        return speed, radial, lateral

    speed, radial, lateral = movement(p)
    speed2, radial2, lateral2 = movement(b + 2)
    preaim = abs((np.degrees(np.arctan2(delta[:, 1], delta[:, 0])) - z[r, p, j, 3]) % 360 - 180)
    view = np.load(OUT / "pastview-local.npz")["possible"][:, -5:]
    sight = np.load(OUT / "sightpast-local.npy", mmap_mode="r")[:, -5:]
    counts = fire["counts"]
    contact = np.load(OUT.parent / "chimera15/contact_local.npy", mmap_mode="r")[:, -4:]
    f = pd.DataFrame(
        dict(
            scored=r < len(scored),
            event=10 * r + i,
            listener=j,
            series=d.series.to_numpy()[r],
            roundid=d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r],
            ct=j >= 5,
            dist=dist,
            angle=err,
            aim=preaim,
            seen=view[r, t, j, i],
            blocked=~sight[r, t, j, i].any(1),
            age=age,
            speed=speed,
            radial=radial,
            lateral=lateral,
            post_speed=speed2,
            post_lateral=lateral2,
            prestop=speed < 40,
            moving=speed >= 80,
            stop=speed2 < 40,
            pre_side=(speed >= 40) & (lateral > abs(radial)),
            side=(speed2 >= 40) & (lateral2 > abs(radial2)),
            pre_fire=counts[r, t - 1, j] > 0,
            post_fire=counts[r, t + 1, j] > 0,
            pre_hit=contact[r, t - 1, j, i] > 0,
            post_hit=contact[r, t + 1, j, i] > 0,
            clean=(z[r, 4 * (t - 1), j, 5] == z[r, 4 * (t + 2), j, 5]) & (z[r, 4 * (t + 2), j, 5] > 0),
            source_alive=z[r, 4 * (t + 1), i, 5] > 0,
        )
    )
    return f[f.clean & (f.speed < 500) & (f.post_speed < 500) & (f.dist <= 2000)]


def match(a, b, tight):
    cols = ["dist", "aim", "speed", "radial", "lateral", "age"]
    scale = [350, 35, 55, 80, 55, 30] if tight else [550, 60, 85, 110, 90, 48]
    gap = (a[cols].to_numpy()[:, None] - b[cols].to_numpy()) / scale
    ok = (abs(gap) <= 1).all(2) & (a.roundid.to_numpy()[:, None] != b.roundid.to_numpy())
    for name in ["seen", "blocked", "pre_fire", "pre_hit", "moving", "prestop", "pre_side", "ct"]:
        ok &= a[name].to_numpy()[:, None] == b[name].to_numpy()
    i, j = linear_sum_assignment(np.where(ok, (gap**2).sum(2), 1e6))
    keep = ok[i, j]
    return a.iloc[i[keep]], b.iloc[j[keep]]


def main():
    f = data()
    rows = []
    for label, g in [("scored", f[f.scored]), ("extra", f[~f.scored]), ("all", f)]:
        for method in ["raw", "matched", "tight", "close_angle"]:
            a = g[g.angle <= 5]
            b = g[(g.angle > 10) & (g.angle <= (30 if method == "close_angle" else 90))]
            if method != "raw":
                a, b = match(a, b, method == "tight")
            for arm, z in [("aligned", a), ("off", b)]:
                for scope, q in [
                    ("all", z),
                    ("blocked", z[z.blocked]),
                    ("moving", z[z.speed >= 80]),
                    ("unseen", z[~z.seen]),
                    ("quiet", z[~z.pre_fire]),
                    ("alive", z[z.source_alive]),
                ]:
                    if q.empty:
                        continue
                    rows.append(
                        dict(
                            split=label,
                            method=method,
                            arm=arm,
                            scope=scope,
                            n=len(q),
                            series=q.series.nunique(),
                            **{
                                c: q[c].mean()
                                for c in [
                                    "speed",
                                    "post_speed",
                                    "lateral",
                                    "post_lateral",
                                    "prestop",
                                    "stop",
                                    "pre_side",
                                    "side",
                                    "pre_fire",
                                    "post_fire",
                                    "pre_hit",
                                    "post_hit",
                                    "dist",
                                    "angle",
                                    "aim",
                                    "seen",
                                    "blocked",
                                    "source_alive",
                                ]
                            },
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "bulletdodge.csv", index=False)
    print(
        out[(out.method == "matched") & ((out.split == "all") | (out.scope == "all"))].round(3).to_string(index=False)
    )


if __name__ == "__main__":
    main()
