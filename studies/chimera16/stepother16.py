"""Damage after movement away from a hidden footstep vs toward.

Hidden = inside nominal radius with four blocked static rays at onset.
Both players survive to the cutoff. Response is the next half second
after the sound, labels start at cutoff 33..128 ticks after sound.
No identification of actual hearing or causal effects.
"""

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("outputs/chimera16")


def observations():
    base = OUT.parent / "chimera12"
    scored = pd.read_csv(base / "rows.csv")
    d = pd.concat([scored, pd.read_csv(base / "extra/rows.csv")], ignore_index=True)
    rounds = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    flags = np.load(OUT / "pulsefeatures-local.npz")["core"][..., 2]
    parts = []
    for (series, demo), ix in d.groupby(["series", "demo"]).indices.items():
        u, col = np.where(flags[ix] > 0)
        i = col // 5
        j = 5 * (1 - i // 5) + col % 5
        r = ix[u]
        with np.load(OUT / "pulse_local" / f"{series}_{demo}.npz") as cache:
            z = cache["pose"][u, j]
            onset = cache["onset"][u, j]
        k = np.arange(len(r))
        x = z[k, :, i]
        assert (x[..., 0] > 0).all() and (z[k, :, j, 0] > 0).all()
        loc = x[:, [0, 1, 3], 1:4]
        dist = np.linalg.norm(loc - onset[:, None, 2:], axis=2)
        assert (dist[:, 1] <= onset[:, 1]).all()
        radial = np.diff(dist, axis=1) * 2
        speed = np.linalg.norm(np.diff(loc[..., :2], axis=1), axis=2) * 2
        rival = (np.arange(10) // 5 == j[:, None] // 5) & (np.arange(10) != j[:, None]) & (z[:, 1, :, 0] > 0)
        offset = z[:, 1, :, 1:4] - loc[:, None, 1]
        gaps = np.where(rival, np.linalg.norm(offset, axis=2), np.inf)
        b = gaps.argmin(1)
        alt = offset[k, b]
        src = onset[:, 2:] - loc[:, 1]
        cos = (alt * src).sum(1) / (gaps.min(1) * dist[:, 1]).clip(min=1)
        close = 2 * (gaps.min(1) - np.linalg.norm(z[k, 1, b, 1:4] - loc[:, 2], axis=1))
        frame = pd.DataFrame(
            dict(
                series=series,
                scored=r < len(scored),
                round_id=rounds[r],
                window=r,
                listener=i,
                side=i // 5,
                source=j,
                nearest=b,
                lag=onset[:, 0],
                dist=dist[:, 1],
                gap=gaps.min(1),
                cosine=cos,
                others=rival.sum(1),
                hp=x[:, 1, 0],
                pre=radial[:, 0],
                move=radial[:, 1],
                early=speed[:, 0],
                speed=speed[:, 1],
                stable=(x[:, 0, 0] == x[:, -1, 0]),
                close=close,
            )
        )
        parts.append(frame[rival.any(1) & (speed.max(1) < 500)])
    f = pd.concat(parts, ignore_index=True)
    f = f.sort_values(["lag", "dist"]).drop_duplicates(["window", "listener"]).reset_index(drop=True)
    r, i, j, b = f[["window", "listener", "source", "nearest"]].to_numpy().T
    lag = np.load(OUT / "outcomes-local.npz")["damage"][r, :, i]
    lag = np.where(lag > 0, lag, 999)
    k = np.arange(len(i))
    emit = lag[k, j].copy()
    lag[k, j] = 999
    for s in (2, 5):
        f[f"other{s}"] = lag.min(1) <= s * 64
        f[f"source{s}"] = emit <= s * 64
        f[f"nearest{s}"] = lag[k, b] <= s * 64
        f[f"any{s}"] = f[f"other{s}"] | f[f"source{s}"]
    return f


def match(f, strict):
    pairs = []
    for _, g in f.groupby(["series", "side"]):
        a, b = g[g.move >= 40], g[g.move <= -40]

        def delta(key, a=a, b=b):
            return abs(a[key].to_numpy()[:, None] - b[key].to_numpy())

        scales = dict(dist=240, gap=350, lag=32, pre=100, early=90, speed=90, others=1)
        if strict:
            scales.update(cosine=0.5, hp=40, pre=20)
        diffs = [delta(k) / s for k, s in scales.items()]
        good = (delta("round_id") > 0) & (np.maximum.reduce(diffs) <= 1)
        ii, jj = np.where(good)
        used = set()
        for n in np.argsort(sum(diffs)[ii, jj]):
            x, y = a.index[ii[n]], b.index[jj[n]]
            if x not in used and y not in used:
                pairs.append((x, y))
                used.update((x, y))
    return np.array(pairs, dtype=int).reshape(-1, 2).T


def main():
    f = observations()
    rows = []
    for name, g in [
        ("all", f),
        ("scored", f[f.scored]),
        ("extra", f[~f.scored]),
        ("other_behind", f[f.cosine < 0]),
        ("other_ahead", f[f.cosine >= 0]),
        ("stable", f[f.stable]),
        ("recent", f[f.lag <= 64]),
    ]:
        for strict in [False, True]:
            l, r = match(g, strict)
            if not len(l):
                continue
            a, b = f.loc[l].reset_index(drop=True), f.loc[r].reset_index(drop=True)
            for s in (2, 5):
                cols = ["dist", "gap", "lag", "pre", "speed", "cosine", "close", "move"]
                cols.extend(f"{k}{s}" for k in ["other", "source", "nearest", "any"])
                delta = a[f"other{s}"].astype(int) - b[f"other{s}"].astype(int)
                by = delta.groupby(a.series).agg(["sum", "size"]).to_numpy()
                ids = np.random.default_rng(16).integers(0, len(by), (3000, len(by)))
                num, den = by[ids].sum(1).T
                low, high = np.quantile(num / den, [0.025, 0.975])
                row = dict(
                    group=name,
                    strict=strict,
                    seconds=s,
                    eligible=len(g),
                    pairs=len(l),
                    series=len(by),
                    positive=(by[:, 0] > 0).sum(),
                    other_delta=delta.mean(),
                    lower=low,
                    upper=high,
                )
                for label, p in [("away", a), ("toward", b)]:
                    for col in cols:
                        row[label + "_" + col.rstrip("25")] = p[col].mean()
                rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "stepother.csv", index=False)
    print(out.iloc[:, :10].round(4).to_string(index=False))
    print(out[out.group == "all"].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
