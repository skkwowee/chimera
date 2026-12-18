"""Movement relative to the nearest live rival <=1000 at a pre-cut anchor.
Rival fired over the preceding half second vs no shots by anyone. Require
moving listeners alive at cutoff who didn't shoot in that preceding bin.
Last 125ms heading and net half-second movement relative to frozen bearing.
Labels are next two seconds of HP damage after cutoff, never matching inputs.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

OUT = Path("outputs/chimera16")


def observations():
    base = OUT.parent / "chimera12"
    scored = pd.read_csv(base / "rows.csv")
    d = pd.concat([scored, pd.read_csv(base / "extra/rows.csv")], ignore_index=True)
    x = np.load(OUT / "finepose-local.npy", mmap_mode="r")
    shot = np.load(OUT / "fireclock-local.npz")["counts"][:, -2] > 0
    v = 8 * np.diff(x[:, 10:, :, :2], axis=1)
    speed = np.linalg.norm(v, axis=3)
    r, i = np.where((x[:, 10:, :, 5] > 0).all(1) & ~shot & (speed[:, 1] >= 80) & (speed.max(1) < 500))
    rival = (np.arange(10) // 5 != i[:, None] // 5) & (x[r, 12, :, 5] > 0)
    diff = x[r, 12, :, :3] - x[r, 12, i, None, :3]
    distance = np.where(rival, np.linalg.norm(diff, axis=2), np.inf)
    j = distance.argmin(1)
    keep = (distance.min(1) <= 1000) & (shot[r, j] | ~shot[r].any(1))
    dist = distance.min(1)[keep]
    r, i, j = r[keep], i[keep], j[keep]
    diff = x[r, 12, j, :2] - x[r, 12, i, :2]
    theta = np.rad2deg(np.arctan2(diff[:, 1], diff[:, 0]))

    def heading(w):
        return abs((np.rad2deg(np.arctan2(w[:, 1], w[:, 0])) - theta + 180) % 360 - 180)

    def classify(w):
        a = heading(w)
        return np.select(
            [np.linalg.norm(w, axis=1) < 40, a < 45, a >= 135], ["stop", "approach", "retreat"], default="sidestep"
        )

    s = speed[r, 1, i]
    gun = np.load(OUT / "hurttype-local.npy", mmap_mode="r")[..., 0]
    lag = gun[r, j, i]
    other = gun[r, :, i]
    first = np.where(other > 0, other, 193).min(1)
    return pd.DataFrame(
        dict(
            row=r,
            listener=i,
            rival=j,
            scored=r < len(scored),
            series=d.series.to_numpy()[r],
            roundid=d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r],
            map=d["map"].to_numpy()[r],
            ct=i >= 5,
            fire=shot[r, j],
            dist=dist,
            speed=s,
            brake=speed[r, 0, i] - s,
            pre=heading(v[r, 1, i]),
            aim=abs((theta - x[r, 12, i, 3] + 180) % 360 - 180),
            reverse=abs((theta - x[r, 12, j, 3]) % 360 - 180),
            clean=x[r, 8, i, 5] == x[r, 12, i, 5],
            survives=x[r, 16, j, 5] > 0,
            before=classify(v[r, 1, i]),
            end=classify(v[r, -1, i]),
            path=classify(v[r, 2:, i].mean(1)),
            hit=(lag > 0) & (lag <= 128),
            first=(lag == first) & (lag <= 128),
            anyhit=first <= 128,
            different_first=(first <= 128) & (lag != first),
        )
    )


def match(g, extra=None, strata=()):
    cols = ["speed", "brake", "pre", "dist", "aim", "reverse"]
    scale = [45, 65, 35, 300, 65, 65]
    if extra:
        cols.extend(extra.keys())
        scale.extend(extra.values())
    left = []
    right = []
    for _, z in g.groupby(["map", "ct", "before", "clean", *strata]):
        a = z[z.fire]
        b = z[~z.fire]
        if a.empty or b.empty:
            continue
        x = a[cols].to_numpy() / scale
        y = b[cols].to_numpy() / scale
        dist, idx = cKDTree(y).query(x, k=10, p=np.inf, distance_upper_bound=1)
        i, k = np.where(dist < 1)
        j = idx[i, k]
        ok = a.roundid.to_numpy()[i] != b.roundid.to_numpy()[j]
        i, j = i[ok], j[ok]
        used = set()
        taken = set()
        for u in np.argsort(((x[i] - y[j]) ** 2).sum(1)):
            if i[u] in used or j[u] in taken:
                continue
            used.add(i[u])
            taken.add(j[u])
            left.append(a.index[i[u]])
            right.append(b.index[j[u]])
    return g.loc[left], g.loc[right]


def main():
    f = observations()
    rows = []
    for split, g in [("scored", f[f.scored]), ("extra", f[~f.scored]), ("all", f)]:
        for arm, z in zip(["fire", "quiet"], match(g), strict=True):
            for scope, s in [
                ("all", z),
                ("clean", z[z.clean]),
                ("live", z[z.survives]),
                ("inbound", z[z.before == "approach"]),
            ]:
                for timing in ["end", "path"]:
                    for name, q in [("all", s), *s.groupby(timing)]:
                        rows.append(
                            dict(
                                split=split,
                                arm=arm,
                                scope=scope,
                                timing=timing,
                                direction=name,
                                n=len(q),
                                series=q.series.nunique(),
                                fraction=len(q) / len(s),
                                hits=q.hit.sum(),
                                **{
                                    c: q[c].mean()
                                    for c in [
                                        "hit",
                                        "first",
                                        "anyhit",
                                        "different_first",
                                        "survives",
                                        "dist",
                                        "speed",
                                        "brake",
                                        "pre",
                                        "aim",
                                        "reverse",
                                    ]
                                },
                            )
                        )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "shotdodge.csv", index=False)
    print(out[(out.scope == "all") & (out.timing == "end")].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
