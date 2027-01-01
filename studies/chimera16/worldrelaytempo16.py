"""Opening gun kill geometry and shot spacing, no training. Development only."""

import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from recoverfield16 import degrees, rays
from worldrelaycadence16 import OUT, episodes


def inputs():
    d = episodes()
    root = Path("outputs/chimera12")
    meta = (
        pd.concat(
            [pd.read_csv(f / "rows.csv", usecols=["series", "demo", "round", "map"]) for f in [root, root / "extra"]],
            ignore_index=True,
        )
        .iloc[d.key]
        .reset_index(drop=True)
    )
    assert d.series.equals(meta.series) and d.demo.equals(meta.demo)
    d[["map", "round"]] = meta[["map", "round"]]
    poses = []
    for (series, demo), g in d.groupby(["series", "demo"], sort=False):
        time.sleep(0.015)
        with np.load(Path(os.environ["BRAUNITE_CACHE"]) / "crocoitefeed" / f"{series}_{demo}.npz") as z:
            idx = g.row.to_numpy()
            for key, column in [("r", "key"), ("t", "tick"), ("p", "k"), ("w", "v")]:
                np.testing.assert_array_equal(z[key][idx], g[column])
            d.loc[g.index, "age"] = (z["t"][idx] - z["start"][idx]) / 64
            poses.append(z["x"][idx, 4])
    assert np.array_equal(
        np.concatenate(list(d.groupby(["series", "demo"], sort=False).indices.values())), np.arange(len(d))
    )
    x = np.concatenate(poses)
    t = np.arange(len(x))
    k = d.k.to_numpy()
    v = d.v.to_numpy()
    live = x[:, :, 5] > 0
    assert live[t, k].all() and not live[t, v].any()
    assert (live.sum(1) == 9).all()
    wall, smoke = rays(d, x, d.age.to_numpy())
    clear = wall & ~smoke & (x[:, :, 14, None] < 0.1)
    angle = degrees(x)
    helpers = live & (np.arange(10) // 5 == v[:, None] // 5)
    return d, x, helpers, clear, angle


def run():
    d, x, m, clear, angle = inputs()
    t = np.arange(len(d))
    k = d.k.to_numpy()
    outgoing = m & clear[t, k, :] & (angle[t, k, :] <= 15)
    incoming = m & clear[t, :, k] & (angle[t, :, k] <= 15)
    d["ready"] = outgoing.any(1).astype(int) + 2 * incoming.any(1)
    d["both"] = (outgoing & incoming).any(1)
    d["access"] = (m & (clear[t, k, :] | clear[t, :, k])).any(1)
    d["scoped"] = x[t, k, 10] > 0
    d["clip"] = x[t, k, 8] > 0
    d["fast"] = d.cadence == "fast"
    d["exchange"] = d.label.isin(["follow", "trade"])
    rows = []
    for name, g in [
        *d.groupby("ready"),
        ("same_pair", d[d.both]),
        ("no_access", d[~d.access]),
        ("multi", d[d.shots >= 2]),
    ]:
        for fast, z in g[g.shots > 0].groupby("fast"):
            rows.append(
                dict(
                    scope=name,
                    fast=fast,
                    n=len(z),
                    follow=sum(z.label == "follow"),
                    trade=sum(z.label == "trade"),
                    exchange=z.exchange.mean(),
                    wins=z.win.sum(),
                    delayed=sum(z.exchange & (z.lead >= 16)),
                    median_ticks=z.lead[z.exchange].median(),
                )
            )
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    out.to_csv(OUT / "worldrelaytempo16_counts.csv", index=False, float_format="%.8f")
    s = np.unique(d.series, return_inverse=True)[1]
    sample = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))
    estimates = []
    for name, cols in [
        ("shots", ["shots"]),
        ("geometry", ["shots", "ready", "access"]),
        ("equipment", ["shots", "ready", "access", "scoped", "clip"]),
    ]:
        cells = d.groupby(cols).ngroup().to_numpy()
        width = cells.max() + 1

        def counts(mask, width=width, cells=cells):
            return np.bincount(s * width + cells, weights=mask, minlength=(s.max() + 1) * width).reshape(-1, width)

        def summarize(mask, counts=counts):
            a = counts(mask)
            return np.vstack([a.sum(0), a[sample].sum(1)])

        fast = d.fast
        slow = d.cadence == "slow"
        a, b = summarize(fast), summarize(slow)
        overlap = (a * b) / np.maximum(a + b, 1)
        diff = summarize(fast & d.exchange) / np.maximum(a, 1) - summarize(slow & d.exchange) / np.maximum(b, 1)
        effect = (overlap * diff).sum(1) / overlap.sum(1)
        assert np.isfinite(effect).all()
        low, high = np.quantile(effect[1:], [0.025, 0.975])
        mask = overlap[0] > 0
        estimates.append(
            dict(control=name, fast=a[0, mask].sum(), slow=b[0, mask].sum(), difference=effect[0], low=low, high=high)
        )
    estimates = pd.DataFrame(estimates)
    print(estimates.to_string(index=False))
    estimates.to_csv(OUT / "worldrelaytempo16_effects.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
