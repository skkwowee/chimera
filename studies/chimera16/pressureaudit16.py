"""Matched calibration for opposing step onsets near a surviving AWP carrier.

All geometry and event summaries use the two seconds through forecast.
Matching on both pre- and post-onset states is descriptive only. Greedy
pairs use different rounds and no round is reused within a comparison.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from steprole16 import observations


def main():
    dev = load_forecasts()[0]
    n = len(dev)
    d, h, _, _ = development()
    np.testing.assert_array_equal(d.win[:n], dev.win)
    obs = observations(d.iloc[:n])
    live = h[:n, -1, :, 5] > 0
    awp = np.load(OUT / "inventory-local.npy", mmap_mode="r")[:n, -1, :, 6] > 0

    def diff(x):
        return x[:, :5].sum(1) - x[:, 5:].sum(1)

    adv = np.sign(diff(awp)) * (diff(live) == 0)
    holder = (adv[:, None] == np.where(np.arange(10) < 5, 1, -1)) & awp
    exact = np.zeros_like(live)
    u = obs[obs.inside & obs.awp]
    exact[u.r, u.k] = True
    step = (exact & holder).any(1)
    assert step.sum() == 246
    # Minimum range to any live enemy and any sight between enemies and holders.
    view = np.load(OUT / "pastview-local.npz")["possible"][:n]
    foe = np.arange(10)[:, None] // 5 != np.arange(10) // 5
    near = []
    sight = []
    for t in range(-5, 0):
        x = h[:n, t]
        active = holder[:, :, None] & foe & (x[:, None, :, 5] > 0)
        dist = np.linalg.norm(x[:, :, None, :3] - x[:, None, :, :3], axis=3)
        near.append(np.where(active, dist, 10000).min((1, 2)))
        sight.append((active & (view[:, t] | view[:, t].transpose(0, 2, 1))).any((1, 2)))
    closest = np.min(near, axis=0)
    seen = np.any(sight, axis=0)
    fired = np.load(OUT / "fireclock-local.npz")["counts"][:n].any((1, 2))
    count = live[:, :5].sum(1)
    plant = h[:n, -1, 0, 13] > 0
    sec = dev.seconds.to_numpy()
    rid = dev.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    series = dev.series.to_numpy()
    maps = dev["map"].to_numpy()
    a = np.flatnonzero(step)
    b = np.flatnonzero((adv != 0) & ~step)

    def same(z):
        return z[a, None] == z[b]

    def gap(z):
        return abs(z[a, None].astype(float) - z[b])

    valid = (
        same(adv)
        & same(plant)
        & same(fired)
        & same(seen)
        & (gap(count) <= 1)
        & (gap(closest) <= 180)
        & (gap(sec) <= 30)
        & ~same(rid)
    )
    cost = gap(closest) / 180 + gap(count) + gap(near[-1]) / 500 + gap(sec) / 30
    rows = []
    for scope, mask in [
        ("all", valid),
        ("map", valid & same(maps)),
        ("series", valid & same(series)),
        ("tight", valid & same(count) & (gap(closest) <= 100)),
        ("near", valid & (closest[a, None] < 1000) & (closest[b] < 1000)),
        ("quiet", valid & ~fired[a, None]),
        ("quiet_hidden", valid & ~fired[a, None] & ~seen[a, None]),
        ("gun", valid & fired[a, None]),
    ]:
        i, j = np.where(mask)
        used = set()
        pairs = []
        for k in np.argsort(cost[i, j], kind="stable"):
            r, s = a[i[k]], b[j[k]]
            if rid[r] in used or rid[s] in used:
                continue
            used.update([rid[r], rid[s]])
            pairs.append((r, s))
        if not pairs:
            continue
        e, c = np.array(pairs).T
        assert len(used) == 2 * len(e)
        win = np.where(adv > 0, dev.win.to_numpy(), 1 - dev.win.to_numpy())
        for split in ("teams", "maps"):
            p = np.load(OUT / f"conversion-{split}-local.npz")["current_awp"]
            prob = np.where(adv > 0, p, 1 - p)
            error = win - prob
            delta = error[e] - error[c]
            omit = [
                delta[(series[e] != g) & (series[c] != g)].mean()
                for g in np.unique(series)
                if ((series[e] != g) & (series[c] != g)).any()
            ]
            rows.append(
                dict(
                    split=split,
                    scope=scope,
                    pairs=len(e),
                    exposed_range=closest[e].mean(),
                    control_range=closest[c].mean(),
                    exposed_win=win[e].mean(),
                    control_win=win[c].mean(),
                    exposed_gap=error[e].mean(),
                    control_gap=error[c].mean(),
                    difference=delta.mean(),
                    omit_min=min(omit),
                    omit_max=max(omit),
                )
            )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "pressureaudit.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
