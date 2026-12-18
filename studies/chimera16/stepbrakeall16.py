"""Net braking and retreat around recent opposing step onsets, development only.

Exact poses at -32, 0, +32 ticks. Earlier speed uses the nearest archived
boundary to -64 ticks and its actual interval. Radial movement uses the
fixed emitter location at onset. No listener receipts are available.
"""

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("outputs/chimera16")


def observations(d, h):
    rows = []
    for (series, demo), ix in d.groupby(["series", "demo"]).indices.items():
        with np.load(OUT / "pulse_local" / f"{series}_{demo}.npz") as data:
            onset, pose = data["onset"], data["pose"]
        assert len(onset) == len(ix)
        a, b = np.where(onset[..., 0] > 0)
        i = np.repeat(a, 5)
        j = np.repeat(b, 5)
        listener = 5 * (1 - j // 5) + np.arange(len(i)) % 5
        r = ix[i]
        x = pose[i, j, :, listener]
        y = pose[i, j, :, j]
        lag, radius = onset[i, j, :2].T
        assert ((lag >= 33) & (lag <= 128)).all()
        old = np.rint((lag + 64) / 32).astype(int)
        duration = (old * 32 - lag - 32) / 64
        assert (duration >= 0.25).all()
        early = h[r, 16 - old, listener]
        active = (x[..., 0] > 0).all(1) & (y[:, 1, 0] > 0) & (early[:, 5] > 0)
        xyz = np.concatenate([early[:, None, :3], x[:, [0, 1, 3], 1:4]], axis=1)
        interval = np.column_stack([duration, np.full((len(r), 2), 0.5)])
        speed = np.linalg.norm(np.diff(xyz[:, :, :2], axis=1), axis=2) / interval
        distance = np.linalg.norm(xyz - onset[i, j, None, 2:], axis=2)
        retreat = np.diff(distance, axis=1) / interval
        ok = active & (speed.max(1) < 500) & (radius > 0)
        quiet = (x[:, :, 0] == x[:, 1:2, 0]).all(1) & (y[:, :, 0] == y[:, 1:2, 0]).all(1)
        rows.append(
            pd.DataFrame(
                dict(
                    series=series,
                    event=r * 10 + j,
                    ct=listener >= 5,
                    radius=radius,
                    dist=distance[:, 2],
                    early=speed[:, 0],
                    pre=speed[:, 1],
                    post=speed[:, 2],
                    early_out=retreat[:, 0],
                    pre_out=retreat[:, 1],
                    post_out=retreat[:, 2],
                    unchanged_hp=quiet,
                )
            )[ok]
        )
    return pd.concat(rows, ignore_index=True)


def main():
    base = OUT.parent / "chimera12"
    d = pd.read_csv(base / "rows.csv")
    h = np.load(base / "history.npy", mmap_mode="r")
    f = observations(d, h)
    f["gap"] = f.dist - f.radius
    f["stop"] = ((f.pre >= 80) & (f.post < 40)).astype(float)
    f["reverse"] = ((f.pre_out < -40) & (f.post_out > 40)).astype(float)
    rows = []

    def summarize(group, zone, g):
        if g.empty:
            return
        slow = g.post - g.pre
        turn = g.post_out - g.pre_out
        pretrend = g.pre - g.early
        radial = g.pre_out - g.early_out
        by = (slow - pretrend).groupby(g.series).mean()
        away = (turn - radial).groupby(g.series).mean()
        rows.append(
            dict(
                group=group,
                zone=zone,
                pairs=len(g),
                events=g.event.nunique(),
                series=len(by),
                distance=g.dist.mean(),
                early=g.early.mean(),
                pre=g.pre.mean(),
                post=g.post.mean(),
                change=slow.mean(),
                pretrend=pretrend.mean(),
                adjusted=(slow - pretrend).mean(),
                slower_series=(by < 0).sum(),
                before_out=g.pre_out.mean(),
                after_out=g.post_out.mean(),
                out_change=turn.mean(),
                out_pretrend=radial.mean(),
                out_adjusted=(turn - radial).mean(),
                away_series=(away > 0).sum(),
                stopped=g.stop.mean(),
                reversed=g.reverse.mean(),
            )
        )

    for group, mask in dict(
        all=f.dist > 0, ct=f.ct, t=~f.ct, moving=f.pre >= 80, quiet_moving=(f.pre >= 80) & f.unchanged_hp
    ).items():
        sub = f[mask]
        for name, sel in dict(
            close=sub.dist < 600, inside=(sub.gap <= 0) & (sub.dist >= 600), outside=(sub.gap > 0) & (sub.gap <= 500)
        ).items():
            summarize(group, name, sub[sel])
        # A single matched pair of listeners per event, around radius and placebo boundaries.
        for offset in [-300, 0, 300]:
            gap = sub.gap - offset
            m = sub[(gap <= 0) & (gap >= -300)].merge(sub[(gap > 0) & (gap <= 300)], on="event", suffixes=("_a", "_b"))
            g = pd.DataFrame(dict(event=m.event, series=m.series_a))
            for key in ["dist", "early", "pre", "post", "early_out", "pre_out", "post_out", "stop", "reverse"]:
                g[key] = m[key + "_a"] - m[key + "_b"]
            g["cost"] = abs(g.pre) / 40 + abs(g.early) / 60 + abs(g.dist) / 300 + abs(g.pre_out) / 80
            ok = (abs(g.pre) <= 40) & (abs(g.early) <= 60) & (abs(g.pre_out) <= 80)
            matched = g[ok].sort_values("cost").drop_duplicates("event")
            summarize(group, f"paired_{offset}", matched)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "stepbrakeall.csv", index=False)
    print(out[(out.group == "all") | (out.zone == "paired_0")].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
