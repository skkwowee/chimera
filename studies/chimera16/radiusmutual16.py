"""Latest recorded opposing step in the last second, no audio receipts.
Match across the nominal radius on absolute distance to boundary, prior
movement, closing speed and aim. Remaining distance gradient checked via
placebo boundaries and narrower bands. Each live ordered pair once.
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
    sound = np.load(OUT / "demosound-local.npz")["events"][:, -2:, :, 1]
    live = x[:, -1, :, 5] > 0
    opp = np.arange(10)[:, None] // 5 != np.arange(10) // 5
    r, i, j = np.where(live[:, :, None] & live[:, None, :] & opp & (sound[..., 0] > 0).any(1)[:, None, :])
    old = (sound[r, 1, j, 0] == 0).astype(int)
    step = sound[r, 1 - old, j]
    age = step[:, 1].astype(int) + 32 * old
    t = 16 - age // 8
    listener = x[r, t, i, :3] + (x[r, t - 1, i, :3] - x[r, t, i, :3]) * (age % 8 / 8)[:, None]
    dist = np.linalg.norm(step[:, 3:] - listener, axis=1)
    assert (step[:, 2] == 1100).all()
    p = t - 1

    def diff(k):
        return x[r, p - k, j, :3] - x[r, p - k, i, :3]

    def speed(a):
        return np.linalg.norm(x[r, p, a, :3] - x[r, p - 4, a, :3], axis=1) * 2

    def angle(k, a):
        v = diff(k)
        theta = np.rad2deg(np.arctan2(v[:, 1], v[:, 0]))
        return abs((theta - x[r, p - k, a, 3] + 180 * (a == i)) % 360 - 180)

    gun = np.load(OUT / "hurttype-local.npy", mmap_mode="r")[..., 0]
    lag = np.where((gun > 0) & (gun <= 128), gun, 129)
    pair = np.minimum(lag, lag.transpose(0, 2, 1))
    first = pair.min(2)
    hit = pair[r, i, j] <= 128
    chosen = hit & (pair[r, i, j] == first[r, i]) & ((pair[r, i] == first[r, i, None]).sum(1) == 1)
    return pd.DataFrame(
        dict(
            scored=r < len(scored),
            series=d.series.to_numpy()[r],
            map=d["map"].to_numpy()[r],
            ct=i >= 5,
            roundid=d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r],
            dist=dist,
            source=speed(j),
            listener=speed(i),
            closing=2 * (np.linalg.norm(diff(4), axis=1) - np.linalg.norm(diff(0), axis=1)),
            aim=angle(0, i),
            reverse=angle(0, j),
            prior=angle(4, i) - angle(0, i),
            age=age,
            hit=hit,
            chosen=chosen,
            shared=chosen & (pair[r, i, j] == first[r, j]),
        )
    )


def match(a, b):
    cols = ["source", "listener", "closing", "aim", "reverse", "prior", "age", "edge"]
    scale = [100, 100, 150, 50, 60, 45, 36, 80]
    l = []
    r = []
    for (name, ct), g in a.groupby(["map", "ct"]):
        h = b[(b["map"] == name) & (b.ct == ct)]
        x = g[cols].to_numpy() / scale
        y = h[cols].to_numpy() / scale
        dist, idx = cKDTree(y).query(x, k=6, p=np.inf, distance_upper_bound=1)
        i, k = np.where(dist < 1)
        j = idx[i, k]
        ok = g.roundid.to_numpy()[i] != h.roundid.to_numpy()[j]
        i, j = i[ok], j[ok]
        used = set()
        taken = set()
        for z in np.argsort(((x[i] - y[j]) ** 2).sum(1)):
            if i[z] in used or j[z] in taken:
                continue
            used.add(i[z])
            taken.add(j[z])
            l.append(g.index[i[z]])
            r.append(h.index[j[z]])
    return l, r


def main():
    f = observations()
    rows = []
    for split, g in [("scored", f[f.scored]), ("extra", f[~f.scored])]:
        for boundary in (900, 1100, 1300):
            for width in (50, 100, 200):
                s = g[abs(g.dist - boundary) <= width].copy()
                s["edge"] = abs(s.dist - boundary)
                a = s[s.dist <= boundary]
                b = s[s.dist > boundary]
                i, j = match(a, b)
                for mode, u, v in [("raw", a, b), ("matched", s.loc[i], s.loc[j])]:
                    for side, z in [("inside", u), ("outside", v)]:
                        if z.empty:
                            continue
                        rows.append(
                            dict(
                                split=split,
                                boundary=boundary,
                                width=width,
                                mode=mode,
                                side=side,
                                n=len(z),
                                series=z.series.nunique(),
                                hits=z.hit.sum(),
                                **{
                                    c: z[c].mean()
                                    for c in [
                                        "hit",
                                        "chosen",
                                        "shared",
                                        "dist",
                                        "source",
                                        "listener",
                                        "closing",
                                        "aim",
                                        "reverse",
                                        "prior",
                                        "age",
                                    ]
                                },
                            )
                        )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "radiusmutual.csv", index=False)
    print(
        out[(out["mode"] == "matched") & ((out.boundary == 1100) | (out.width == 100))].round(5).to_string(index=False)
    )


if __name__ == "__main__":
    main()
