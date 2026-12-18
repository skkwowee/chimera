"""Half-second movement reversals around enemy step onsets, development only.

The pre-onset placebo uses interpolation at -64 ticks. The other three
boundaries are exact. Damage starts at the later forecast cutoff and
conditions on surviving until then. No audio reception or target inferred.
"""

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("outputs/chimera16")


def prepare(d, h):
    out = []
    for (series, demo), ix in d.groupby(["series", "demo"]).indices.items():
        with np.load(OUT / "pulse_local" / f"{series}_{demo}.npz") as cache:
            onset, pose = cache["onset"], cache["pose"]
        a, b = np.where(onset[..., 0] > 0)
        s = np.repeat(b, 5)
        u = np.repeat(a, 5)
        i = 5 * (1 - s // 5) + np.arange(len(u)) % 5
        r = ix[u]
        x = pose[u, s, :, i]
        y = pose[u, s, :, s]
        lag, radius = onset[u, s, :2].astype(int).T
        assert ((lag > 32) & (lag <= 128)).all()
        t = 16 - (lag + 64) // 32
        frac = (lag % 32)[:, None] / 32
        early = h[r, t, i, :3] * (1 - frac) + h[r, t - 1, i, :3] * frac
        xyz = np.concatenate([early[:, None, :], x[:, [0, 1, 3], 1:4]], 1)
        v = np.diff(xyz[..., :2], axis=1) * 2
        speed = np.linalg.norm(v, axis=2)
        direction = v / speed[..., None].clip(min=1)
        reverse = ((direction[:, 1:] * direction[:, :-1]).sum(2) <= -0.5) & (speed[:, 1:] >= 40)
        point = onset[u, s, None, 2:]
        dist = np.linalg.norm(point - xyz, axis=2)
        close = -np.diff(dist, axis=1) * 2
        valid = (h[r, -1, i, 5] > 0) & (y[:, 1, 0] > 0) & (x[..., 0] > 0).all(1) & (speed.max(1) < 500) & (radius > 0)
        # Both baseline headings must be estimable. No post speed filter.
        valid &= (speed[:, :2] >= 60).all(1) & (dist[:, 2] <= radius)
        ok = (x[:, :, 0] == x[:, 1:2, 0]).all(1) & (y[:, :, 0] == y[:, 1:2, 0]).all(1)
        out.append(
            pd.DataFrame(
                dict(
                    series=series,
                    window=r,
                    event=10 * r + s,
                    listener=i,
                    source=s,
                    lag=lag,
                    distance=dist[:, 2],
                    speed=speed[:, 1],
                    early=speed[:, 0],
                    closing=close[:, 1],
                    hp=x[:, 1, 0],
                    stable=ok,
                    prior=reverse[:, 0],
                    reverse=reverse[:, 1],
                    stopped=speed[:, 2] < 40,
                    sustained=speed[:, 2] >= 60,
                    retreat=(close[:, 1] >= 40) & (close[:, 2] <= -40),
                    aligned=lag % 32 == 0,
                )
            )[valid]
        )
    f = pd.concat(out, ignore_index=True)
    f = f.sort_values(["lag", "distance"]).drop_duplicates(["window", "listener"]).reset_index(drop=True)
    r, i, j = f[["window", "listener", "source"]].to_numpy().T
    p = np.load(OUT / "pulsefeatures-local.npz")["core"][r, i * 5 + j % 5, :3]
    f["blocked"] = p[:, 2] > 0
    damage = np.load(OUT / "outcomes-local.npz")["damage"][r, :, i]
    first = np.where(damage > 0, damage, 999)
    unique = (first == first.min(1, keepdims=True)).sum(1) == 1
    for seconds in [2, 5]:
        f[f"hit{seconds}"] = first.min(1) <= 64 * seconds
        f[f"source{seconds}"] = f[f"hit{seconds}"] & unique & (first.argmin(1) == j)
    return f


def match(f, teammate):
    pairs = []
    keys = ["event"] if teammate else ["series", f.listener // 5]
    for _, g in f.groupby(keys):
        if len(g) < 2 or not g.reverse.any():
            continue
        a, b = g[g.reverse], g[~g.reverse]

        def gap(field, a=a, b=b):
            return abs(a[field].to_numpy()[:, None] - b[field].to_numpy())

        gaps = [gap("speed") / 60, gap("early") / 100, gap("distance") / 300, gap("closing") / 100]
        if teammate:
            gaps = [gap("speed") / 90, gap("distance") / 500, gap("closing") / 160]
        ok = np.maximum.reduce(gaps) <= 1
        if not teammate:
            ok &= (gap("window") > 0) & (gap("lag") <= 32)
        u, v = np.where(ok)
        used = set()
        for k in np.argsort(sum(gaps)[u, v]):
            left, right = a.index[u[k]], b.index[v[k]]
            if left not in used and right not in used:
                used.update([left, right])
                pairs.append((left, right))
    return np.array(pairs, dtype=int).reshape(-1, 2).T


def main():
    base = OUT.parent / "chimera12"
    d = pd.read_csv(base / "rows.csv")
    f = prepare(d, np.load(base / "history.npy", mmap_mode="r"))
    rows = []

    def report(scope, group, x):
        if not len(x):
            return
        delta = x.reverse.astype(float) - x.prior.astype(float)
        by = delta.groupby(x.series).mean()
        rows.append(
            dict(
                scope=scope,
                group=group,
                links=len(x),
                events=x.event.nunique(),
                series=len(by),
                positive=(by > 0).sum(),
                earlier=x.prior.sum(),
                reversals=x.reverse.sum(),
                change=delta.mean(),
                pre_speed=x.speed.mean(),
                distance=x.distance.mean(),
                approach=x.closing.mean(),
                stopped=x.stopped.sum(),
                retreat=x.retreat.sum(),
                hit2=x.hit2.sum(),
                source2=x.source2.sum(),
                hit5=x.hit5.sum(),
                source5=x.source5.sum(),
            )
        )

    for key, ok in dict(
        all=f.lag > 0,
        stable=f.stable,
        blocked=f.blocked,
        approach=f.closing >= 40,
        exact=f.aligned,
        sustained=f.sustained,
        prior_speed_matched=abs(f.speed - f.early) <= 40,
    ).items():
        g = f[ok]
        report(key, "all", g)
        report(key, "reverse", g[g.reverse])
        report(key, "other", g[~g.reverse])
    for label, subset, teammate in [
        ("same_step", f, True),
        ("matched", f, False),
        ("stable_matched", f[f.stable], False),
    ]:
        a, b = match(subset, teammate)
        report(label, "reverse", f.loc[a])
        report(label, "other", f.loc[b])
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "stepreverse.csv", index=False)
    print(
        table[(table.group == "all") | table.scope.isin(["same_step", "matched", "stable_matched"])]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
