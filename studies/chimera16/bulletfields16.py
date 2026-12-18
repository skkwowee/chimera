"""Development fire_bullets field audit, one latest shot per slot and cutoff.

Directions use the closest living enemy torso in angular distance at the
preceding 8 Hz sample. A hit means a recorded firearm HP loss on that
same tick. Neither impact locations nor intention are observed.
"""

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("outputs/chimera16")
FIELDS = ["inaccuracy", "spread", "recoil", "ammo", "item", "scoped", "inair", "sound_type"]


def observations():
    n = len(pd.read_csv(OUT.parent / "chimera12/rows.csv"))
    shot = np.load(OUT / "bulletpose-local.npy")
    r, i = np.where(shot[..., 0] > 0)
    a = shot[r, i]
    lag = a[:, 0].astype(int) - 1
    pre = np.load(OUT / "finepose-local.npy", mmap_mode="r")[r, 15 - lag // 8]
    rival = (pre[..., 5] > 0) & (np.arange(10) // 5 != i[:, None] // 5)
    rel = pre[..., :3] - a[:, None, 1:4]
    rel[..., 2] += 45
    dist = np.linalg.norm(rel, axis=2)
    p, y = np.deg2rad(a[:, 4:6]).T
    f = np.c_[np.cos(p) * np.cos(y), np.cos(p) * np.sin(y), -np.sin(p)]
    cos = (f[:, None] * rel).sum(2) / dist.clip(min=1)
    angle = np.where(rival, np.rad2deg(np.arccos(cos.clip(-1, 1))), 999)
    j = angle.argmin(1)
    k = np.arange(len(j))
    damage = np.load(OUT / "spraypast-local.npy")[r, i]
    exact = lag == np.load(OUT / "fireclock-local.npz")["age"][r, i]
    ready = np.load(OUT / "readystate-local.npy")[r, -1, i]
    df = pd.DataFrame(a[:, 7:], columns=FIELDS)
    df["scored"] = r < n
    df["exact"] = exact
    df["eligible"] = exact & rival.any(1) & (pre[k, i, 5] > 0)
    df["angle"] = angle.min(1)
    df["distance"] = dist[k, j]
    df["aligned"] = df.angle <= 2
    df["hit"] = damage[:, 0] == lag + 1
    df["correct"] = damage[:, 1] == j
    df["clip_now"] = (lag == 0) & (ready[:, 0] >= 4) & (ready[:, 1] >= 0) & (ready[:, 2] == 0)
    df["clip_gap"] = df.ammo - ready[:, 1]
    return df


def main():
    f = observations()
    rows = []
    for key, z in dict(all=f, scored=f[f.scored], extra=f[~f.scored]).items():
        for col in FIELDS:
            v = z[col]
            x = v[v >= 0]
            rows.append(
                dict(
                    split=key,
                    field=col,
                    band="distribution",
                    slots=len(z),
                    missing=(v < 0).sum(),
                    distinct=x.nunique(),
                    minimum=x.min(),
                    p10=x.quantile(0.1),
                    median=x.median(),
                    p90=x.quantile(0.9),
                    maximum=x.max(),
                )
            )
        q = z[z.eligible]

        def report(g, field, band, key=key):
            if not len(g):
                return
            close = g[g.aligned]
            clip = g[g.clip_now].clip_gap
            rows.append(
                dict(
                    split=key,
                    field=field,
                    band=band,
                    slots=len(g),
                    aligned=g.aligned.mean(),
                    aligned_count=len(close),
                    hit=g.hit.mean(),
                    hit_count=g.hit.sum(),
                    hit_aligned=close.hit.mean(),
                    hit_other=g[~g.aligned].hit.mean(),
                    direction_accuracy=g[g.hit].correct.mean(),
                    median_angle=g.angle.median(),
                    median_distance=g.distance.median(),
                    clip_checks=len(clip),
                    same_clip=(clip == 0).sum(),
                    one_more=(clip == 1).sum(),
                    sound9=(g.sound_type == 9).sum(),
                    spread_levels=g.spread.nunique(),
                    items=g.item.nunique(),
                )
            )

        report(q, "all", "exact")
        for item, g in q.groupby("item"):
            report(g, "item", str(int(item)))
        for col in ["spread", "sound_type"]:
            for val, g in q.groupby(col):
                report(g, col, f"{val:.7g}")
        for category, g in [("", q), ("_AK", q[q.item == 7])]:
            for col, cuts in dict(inaccuracy=[0.01, 0.02, 0.05, 0.1], recoil=[0, 2, 5, 10], ammo=[3, 10, 20]).items():
                for band, h in g.groupby(pd.cut(g[col], [-np.inf, *cuts, np.inf]), observed=True):
                    report(h, col + category, str(band))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "bulletfields.csv", index=False)
    print(
        out[(out.split == "all") & out.field.isin(["all", "inaccuracy", "sound_type", "inaccuracy_AK", "recoil_AK"])]
        .round(4)
        .to_string(index=False)
    )
    print(out[(out.split == "all") & (out.field == "item")][["band", "slots", "spread_levels", "sound9"]])


if __name__ == "__main__":
    main()
