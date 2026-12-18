"""Holding vs newly acquiring a projected opening. Fixed current bearing
for prior yaw, live opposing pair, current torso ray blocked, projected
torso ray opens at 250 or 500 ms. Interaction scored in next two seconds.
Enemy gunfire means this rival fired during the prior two seconds.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

OUT = Path("outputs/chimera16")


def observations():
    base = OUT.parent / "chimera12"
    scored = pd.read_csv(base / "rows.csv")
    d = pd.concat([scored, pd.read_csv(base / "extra/rows.csv")], ignore_index=True)
    z = np.load(OUT / "finepose-local.npy", mmap_mode="r")
    sight = np.load(OUT / "sightpast-local.npy", mmap_mode="r")[:, -1]
    ray = np.load(OUT / "fineray-local.npy", mmap_mode="r")[..., 0, :]
    r, i, j = np.where(~sight[..., 0] & ray.any(3))
    assert (i // 5 != j // 5).all()
    delta = z[r, -1, j, :3] - z[r, -1, i, :3]
    yaw = np.rad2deg(np.arctan2(delta[:, 1], delta[:, 0]))
    err = abs((yaw[:, None] - z[r, -5:, i, 3] + 180) % 360 - 180)
    reverse = abs((yaw - z[r, -1, j, 3]) % 360 - 180)
    age = np.load(OUT / "fireclock-local.npz")["age"][r, j]
    gun = np.load(OUT / "hurttype-local.npy", mmap_mode="r")[..., 0]
    lag = np.where((gun > 0) & (gun <= 128), gun, 129)
    a = lag[r, i, j]
    b = lag[r, j, i]
    first = np.minimum(lag.min(1), lag.min(2))

    def speed(k):
        return np.linalg.norm(z[r, -1, k, :2] - z[r, -2, k, :2], axis=1) * 8

    f = pd.DataFrame(
        dict(
            scored=r < len(scored),
            series=d.series.to_numpy()[r],
            roundid=d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r],
            ct=i >= 5,
            blocked=~sight[r, i, j].any(1),
            soon=ray[r, i, j, 0],
            speed=speed(i),
            enemy_speed=speed(j),
            dist=np.linalg.norm(delta, axis=1),
            reverse=reverse,
            angle=err[:, -1],
            hold=err.max(1) <= 10,
            turn=err[:, 0] > 10,
            hard=err[:, 0] > 20,
            fired=age >= 0,
            recent=(age >= 0) & (age < 32),
            dealt=a < b,
            taken=b < a,
            tie=(a == b) & (a <= 128),
            first_dealt=(a < b) & (a == first[r, i]),
            shared=(a < b) & (a == first[r, i]) & (a == first[r, j]),
            early=(a < b) & (a <= 32),
        )
    )
    return f[f.angle <= 10]


def matched(a, b, tight):
    cols = ["angle", "speed", "enemy_speed", "dist", "reverse"]
    scale = [2, 50, 65, 400, 45] if tight else [3, 75, 100, 650, 75]
    if tight == 2:
        scale = [1, 20, 50, 300, 30]
    gap = (a[cols].to_numpy()[:, None] - b[cols].to_numpy()) / scale
    ok = (abs(gap) <= 1).all(2) & (a.roundid.to_numpy()[:, None] != b.roundid.to_numpy())
    for c in ["ct", "fired"]:
        ok &= a[c].to_numpy()[:, None] == b[c].to_numpy()
    i, j = linear_sum_assignment(np.where(ok, (gap**2).sum(2), 1e6))
    v = ok[i, j]
    return a.iloc[i[v]], b.iloc[j[v]]


def main():
    f = observations()
    rows = []
    for split, g in [("scored", f[f.scored]), ("extra", f[~f.scored]), ("all", f)]:
        for scope, s in [
            ("torso", g),
            ("blocked", g[g.blocked]),
            ("fast_rival", g[g.enemy_speed >= 100]),
            ("large_turn", g[g.hold | g.hard]),
        ]:
            for cue, q in [("all", s), ("fire", s[s.fired]), ("silent", s[~s.fired]), ("recent", s[s.recent])]:
                a, b = q[q.hold], q[q.turn]
                for mode, (u, v) in [
                    ("raw", (a, b)),
                    ("matched", matched(a, b, False)),
                    ("tight", matched(a, b, True)),
                    ("strict", matched(a, b, 2)),
                ]:
                    for arm, x in [("hold", u), ("turn", v)]:
                        if x.empty:
                            continue
                        rows.append(
                            dict(
                                split=split,
                                scope=scope,
                                cue=cue,
                                mode=mode,
                                arm=arm,
                                n=len(x),
                                series=x.series.nunique(),
                                wins=x.dealt.sum(),
                                losses=x.taken.sum(),
                                ties=x.tie.sum(),
                                **{
                                    c: x[c].mean()
                                    for c in [
                                        "dealt",
                                        "taken",
                                        "first_dealt",
                                        "shared",
                                        "early",
                                        "angle",
                                        "speed",
                                        "enemy_speed",
                                        "dist",
                                        "reverse",
                                        "soon",
                                    ]
                                },
                            )
                        )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "holdshot.csv", index=False)
    print(out[(out.scope == "torso") & (out["mode"] == "matched")].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
