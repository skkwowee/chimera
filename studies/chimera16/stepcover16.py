"""Same-step co-turns by opposing teammates in scored development replays.

Use fixed horizontal bearings at onset for both half-second intervals.
One control target per listener pair is selected by geometry, never turns.
Silence means no sampled step in the emitter's half-second bin only.
"""

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("outputs/chimera16")


def wrap(a):
    return abs((a + 180) % 360 - 180)


def pairs(d):
    sound = np.load(OUT / "demosound-local.npz")["events"][: len(d), :, :, 1, 0]
    flags = np.load(OUT / "pulsefeatures-local.npz")["core"][: len(d), :, :3]
    samples = []
    for (series, demo), ix in d.groupby(["series", "demo"]).indices.items():
        with np.load(OUT / "pulse_local" / f"{series}_{demo}.npz") as z:
            onset, pose = z["onset"], z["pose"]
        a, b = np.where(onset[..., 0] > 0)
        row = ix[a]
        v = pose[a, b].transpose(0, 2, 1, 3)
        lag, radius = onset[a, b, :2].astype(int).T
        assert ((lag >= 33) & (lag <= 128)).all()
        bin_id = 7 - lag // 32
        assert (sound[row, bin_id, b] > 0).all()
        delta = onset[a, b, None, 2:] - v[:, :, 1, 1:4]
        dist = np.linalg.norm(delta, axis=2)
        eligible = ((np.arange(10) // 5) != b[:, None] // 5) & (v[..., 0] > 0).all(2) & (dist <= radius[:, None])
        u, i, j = np.where(eligible[:, :, None] & eligible[:, None, :] & np.triu(np.ones((10, 10), bool), 1))
        if not len(u):
            continue
        src = b[u]
        listeners = np.stack([i, j], 1)
        dst = v[u[:, None], listeners]
        choices = src[:, None] // 5 * 5 + np.arange(5)
        candidate = v[u[:, None], choices, 1]
        loc = candidate[:, :, 1:4].copy()
        r = np.arange(len(u))
        loc[r, src % 5] = onset[a[u], src, 2:]
        diff = loc[:, :, None, :] - dst[:, None, :, 1, 1:4]
        angle = np.rad2deg(np.arctan2(diff[..., 1], diff[..., 0]))
        gap = np.linalg.norm(diff, axis=3).clip(min=1)
        err = wrap(angle[:, :, :, None] - dst[:, None, :, :, 4])
        actual = err[r, src % 5]
        ratio = np.abs(np.log(gap / gap[r, src % 5, None]))
        separation = wrap(angle - angle[r, src % 5, None])
        offset = abs(err[..., 1] - actual[:, None, :, 1])
        quiet = sound[row[u, None], bin_id[u, None], choices] == 0
        ok = (candidate[..., 0] > 0) & quiet & (choices != src[:, None])
        cost = (ratio / np.log(2) + offset / 45).mean(2)
        ok &= (ratio <= np.log(2)).all(2) & (offset <= 45).all(2) & (separation >= 10).all(2)
        other = np.where(ok, cost, np.inf).argmin(1)
        ctrl = err[r, other]
        equal = (dst[..., 0] == dst[:, :, 1:2, 0]).all((1, 2))
        srcpose = v[u, src, :, 0]
        equal &= (srcpose == srcpose[:, 1, None]).all(1)
        e = flags[row[u, None], listeners * 5 + src[:, None] % 5]
        hidden = (e[:, :, 2] > 0).all(1)
        info = dict(
            series=series,
            event=row[u] * 10 + src,
            ct=i >= 5,
            hidden=hidden,
            stable=equal,
            matched=ok.any(1),
            strict=ok.any(1) & (offset[r, other] <= 25).all(1) & (ratio[r, other] <= np.log(1.5)).all(1),
        )
        for kind, x in [("source", actual), ("control", ctrl)]:
            for t, k, l in [("before", 0, 1), ("after", 1, 3)]:
                gain = x[:, :, k] - x[:, :, l]
                info[kind + t + "gain"] = gain.mean(1)
                info[kind + t + "both"] = (gain >= 10).all(1).astype(float)
                info[kind + t + "one"] = (gain >= 10).mean(1)
                info[kind + t + "minimum"] = gain.min(1)
        samples.append(pd.DataFrame(info))
    return pd.concat(samples, ignore_index=True)


def main():
    d = pd.read_csv(OUT.parent / "chimera12/rows.csv")
    z = pairs(d)
    rows = []
    for name, mask in dict(
        all=z.event >= 0, blocked=z.hidden, stable=z.stable, ct=z.ct, t=~z.ct, strict=z.strict
    ).items():
        for kind in ["source", "matched_source", "matched_control", "paired_difference"]:
            f = z[mask] if kind == "source" else z[mask & z.matched]
            # Average all qualifying listener pairs within an onset before aggregating.
            stats = f.groupby(["series", "event"]).mean()

            def values(t, key, stats=stats, kind=kind):
                real = stats["source" + t + key]
                alt = stats["control" + t + key]
                return alt if kind == "matched_control" else real - alt if kind == "paired_difference" else real

            for metric in ["both", "one", "gain", "minimum"]:
                before = values("before", metric)
                after = values("after", metric)
                change = after - before
                by = change.groupby(level=0).mean()
                rows.append(
                    dict(
                        sample=name,
                        comparison=kind,
                        metric=metric,
                        pairs=len(f),
                        events=len(stats),
                        series=len(by),
                        before=before.mean(),
                        after=after.mean(),
                        change=change.mean(),
                        series_change=by.mean(),
                        positive=(by > 0).sum(),
                    )
                )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "stepcover.csv", index=False)
    print(
        table[(table.metric == "both") | ((table.metric == "gain") & (table["sample"] == "all"))]
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
