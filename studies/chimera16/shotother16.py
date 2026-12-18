"""After a hidden enemy shot, does turning coincide with later gun damage
from a different opponent? Descriptive only, no inferred audio receipts.
Use nearest eligible firing source per listener-window, frozen bearing,
and damage from the cutoff onward. Match without replacement by map,
listener side and pre-turn covariates across different rounds.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from scipy.optimize import linear_sum_assignment
from shotorient16 import events


def matched(a, b, tight):
    cols = ["distance", "initial", "prior", "speed", "near", "hp", "others", "seconds"]
    scales = np.array([500, 35, 40, 140, 550, 55, 2, 60])
    if tight:
        scales = np.array([400, 16, 30, 45, 450, 50, 2, 50])
    left = []
    right = []
    for key, g in a.groupby(["map", "ct"]):
        y = b[(b["map"] == key[0]) & (b.ct == key[1])]
        if y.empty:
            continue
        diff = (g[cols].to_numpy()[:, None] - y[cols].to_numpy()) / scales
        ok = (abs(diff) <= 1).all(2) & (g.roundid.to_numpy()[:, None] != y.roundid.to_numpy())
        s, t = linear_sum_assignment(np.where(ok, (diff**2).sum(2), 1e6))
        valid = ok[s, t]
        left.extend(g.index[s[valid]])
        right.extend(y.index[t[valid]])
    return left, right


def main():
    dev = load_forecasts()[0]
    _, h, _, _ = development()
    f = events(h, len(dev))
    f = f[f.enemy & f.blocked & ~f.visible & ~f.shot & ~f.dealt & ~f.hurt]
    f = f.sort_values(["distance", "bin"]).drop_duplicates(["window", "slot"]).copy()
    r, i, j, t = f[["window", "slot", "source", "bin"]].to_numpy().T
    x = h[r, t - 5]
    others = (np.arange(10) // 5 != i[:, None] // 5) & (np.arange(10) != j[:, None]) & (x[:, :, 5] > 0)
    pos = h[r, t - 5, i, :3]
    f["near"] = np.where(others, np.linalg.norm(x[:, :, :3] - pos[:, None], axis=2), np.inf).min(1)
    f["speed"] = 2 * np.linalg.norm(pos - h[r, t - 6, i, :3], axis=1)
    f["hp"] = x[np.arange(len(r)), i, 5]
    f["others"] = others.sum(1)
    f["ct"] = i >= 5
    f["roundid"] = dev.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    for c in ["map", "series", "seconds"]:
        f[c] = dev[c].to_numpy()[r]
    f["gain"] = f.during + f.post
    lag = np.load(OUT / "hurttype-local.npy", mmap_mode="r")[r, :, i, 0]
    src = lag[np.arange(len(r)), j]
    other = np.where(others & (lag > 0), lag, 193).min(1)
    f["other"] = other <= 192
    f["other1"] = other <= 64
    f["sourcehit"] = src > 0
    f["otherfirst"] = (other <= 192) & ((src == 0) | (other < src))
    f["live"] = h[r, -1, i, 5] > 0
    f["source_live"] = h[r, -1, j, 5] > 0
    f = f[f.live & (f.others > 0)]
    rows = []
    for name, g in [
        ("all", f),
        ("tight", f),
        ("tight_near", f[f.distance <= 1500]),
        ("near", f[f.distance <= 1500]),
        ("source_alive", f[f.source_live]),
        ("last", f[f.bin == 2]),
        ("isolated", f[f.isolated]),
    ]:
        for turn in ["gain", "post"]:
            a = g[g[turn] >= 15]
            for label, b in [("flat", g[g[turn].abs() < 10]), ("away", g[g[turn] <= -15])]:
                u, v = matched(a, b, name.startswith("tight"))
                for arm, z in [
                    ("toward", a),
                    ("control", b),
                    ("matched_toward", g.loc[u]),
                    ("matched_control", g.loc[v]),
                ]:
                    if z.empty:
                        continue
                    rows.append(
                        dict(
                            scope=name,
                            turn=turn,
                            comparison=label,
                            arm=arm,
                            n=len(z),
                            windows=z.window.nunique(),
                            series=z.series.nunique(),
                            other=z.other.sum(),
                            rate=z.other.mean(),
                            other1=z.other1.mean(),
                            first=z.otherfirst.mean(),
                            source=z.sourcehit.mean(),
                            **{
                                c: z[c].mean()
                                for c in [
                                    "distance",
                                    "near",
                                    "initial",
                                    "prior",
                                    "speed",
                                    "others",
                                    "hp",
                                    "seconds",
                                    "gain",
                                    "post",
                                ]
                            },
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "shotother.csv", index=False)
    print(out[(out.arm.str.startswith("matched")) & (out.turn == "gain")].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
