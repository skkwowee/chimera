"""Offline spectator plant-watch rules. No fitting or current-round endpoint inputs.

Current carrier position and recent motion use prior-round forkpath regions.
Zone is current carrier bomb-zone occupancy. Each rule fires once at its
first eligible cutoff in each sampled round; an early miss cannot be retried.
Outcomes use event timestamps only, never final plant positions. Any site.
Precision uses every alert. Recall denominators count rounds with at least
one opportunity in the specified horizon for that input pool. Also report
recall over every planted round represented in that development subset.
"""

import numpy as np
import pandas as pd
from history16 import DEST, OUT, development, load_forecasts


def first_alerts(d, h):
    with np.load(OUT / "forkpath-local.npz") as f:
        source = f["source"]
        dist = f["dist"]
    assert (source < d["round"].to_numpy()).all()
    c = np.load(OUT / "inventory-local.npy", mmap_mode="r")[:, -1, :5, 0]
    r = np.arange(len(d))
    holder = c.argmax(1)
    eligible = (c.sum(1) == 1) & (h[:, -1, 0, 13] == 0) & (h[r, -1, holder, 5] > 0)
    known = source > 0
    assert not (known & ~eligible).any()
    zone = np.load(OUT / "zones-local.npy", mmap_mode="r")[r, -1, holder] > 0
    site = dist[r, :, -1, holder, 0].argmin(1)
    path = dist[r, site, :, holder, 0]
    now = path[:, 2]
    moving = path[:, 0] - now >= 150
    continuous = (path[:, 0] > path[:, 1]) & (path[:, 1] > now)
    rules = {"carrier": eligible, "zone": zone}
    for threshold in [300, 600, 900]:
        close = known & (now <= threshold)
        rules[f"near_{threshold}"] = close
        rules[f"approach_{threshold}"] = close & moving
        rules[f"zone_or_approach_{threshold}"] = zone | (close & moving)
    rules["zone_or_steady_600"] = zone | (known & (now <= 600) & moving & continuous)
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    order = np.argsort(d.seconds.to_numpy(), kind="stable")
    calls = {}
    for pool, base in [("known", known), ("carrier", eligible)]:
        for rule, flag in rules.items():
            if pool == "carrier" and rule.startswith(("near_", "approach_")):
                continue
            ids = order[(flag & base)[order]]
            ix = ids[np.unique(rd[ids], return_index=True)[1]]
            calls[pool, rule] = (base, ix)
    return rd, calls


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    rd, calls = first_alerts(d, h)
    # Labels only, after all first alerts have been selected.
    plant = np.full(len(d), np.nan)
    for (series, demo), ix in d.groupby(["series", "demo"]).indices.items():
        clock = np.load(DEST / "clock_local" / f"{series}_{demo}.npy", mmap_mode="r")
        plant[ix] = clock[d["round"].to_numpy()[ix] - 1, 0] / 64
    lag = plant - d.seconds.to_numpy()
    np.testing.assert_array_equal(lag <= 0, h[:, -1, 0, 13] > 0)
    hit = (lag > 0) & (lag <= 20)
    early = hit & (lag >= 5)
    rows = []
    for split, s in [
        ("pooled", np.arange(len(d)) >= 0),
        ("scored", np.arange(len(d)) < n),
        ("extra", np.arange(len(d)) >= n),
    ]:
        plants = np.unique(rd[s & np.isfinite(plant)]).size
        for (pool, rule), (base, ix) in calls.items():
            selected = ix[s[ix]]
            count = hit[selected].sum()
            useful = early[selected].sum()
            positive = np.unique(rd[s & base & hit]).size
            positive5 = np.unique(rd[s & base & early]).size
            assert useful <= positive5 and count <= positive
            rows.append(
                dict(
                    split=split,
                    pool=pool,
                    rule=rule,
                    alerts=len(selected),
                    hits=count,
                    precision=count / len(selected),
                    positive_rounds=positive,
                    recall=count / positive,
                    hits_5_to_20=useful,
                    precision5=useful / len(selected),
                    positive5=positive5,
                    recall5=useful / positive5,
                    median_hit_lead=np.median(lag[selected][hit[selected]]),
                    all_plants=plants,
                    recall_all=count / plants,
                    recall5_all=useful / plants,
                    never_planted=np.isnan(lag[selected]).sum(),
                )
            )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "plantwatch.csv", index=False, float_format="%.6f")
    print(df[(df.pool == "known") & (df.split != "pooled")].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
