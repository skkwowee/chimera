"""Retrospective firearm HP reply timing, one eligible window per observation.

The victim must have a live teammate at the first hit. Direct and helper
responses can overlap. Death is a competing event and round end is absorbing.
Armor and kit status refer to the forecast cutoff. No future fields are inputs.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    gun = np.load(OUT / "hurttype-local.npy", mmap_mode="r")[:, :, :, 0]
    ticks = np.where(gun > 0, gun, 999)
    first = ticks.min((1, 2))
    edges = ticks == first[:, None, None]
    r, i, j = np.where(edges & ((first <= 128) & (edges.sum((1, 2)) == 1))[:, None, None])
    assert (r < n).sum() == 2081 and len(np.unique(r)) == len(r)
    t = first[r]
    death = np.load(OUT / "outcomes-local.npz")["when"][r]
    live = (h[r, -1, :, 5] > 0) & ((death == 0) | (death >= t[:, None]))
    slots = np.arange(10)
    a = np.arange(len(r))
    assert (live[a, i] & live[a, j]).all()
    helper = live & (slots // 5 == j[:, None] // 5) & (slots != j[:, None])
    valid = helper.any(1)
    # Reverse edges have no earlier hit because this is the unique first hit.
    back = ticks[r, :, i] - t[:, None]
    direct = back[a, j]
    assist = np.where(helper, back, 999).min(1)
    assert (direct > 0).all() and (assist > 0).all()
    dead = death[a, j] == t
    assert (direct[dead] > 64).all()
    assert ((direct <= 64) & (r < n)).sum() == 509
    assert ((assist <= 64) & (direct > 64) & (r < n)).sum() == 159
    armor = h[r, -1, j, 6] > 0
    kit = np.load(OUT / "kits-local.npy", mmap_mode="r")[r, -1, j] > 0
    assert (j[kit] >= 5).all()
    groups = dict(
        all=valid,
        armor=armor,
        no_armor=~armor,
        ct_kit=(j >= 5) & kit,
        ct_no_kit=(j >= 5) & ~kit,
        ct_armor_kit=(j >= 5) & armor & kit,
        ct_armor_no_kit=(j >= 5) & armor & ~kit,
    )
    ids = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    series = d.series.to_numpy()[r]
    won = d.win.to_numpy()[r] == (j < 5)
    rows = []
    for scope, take in [("scored", r < n), ("extra", r >= n)]:
        for name, flag in groups.items():
            for status, select in [("all", valid), ("killed", dead), ("survived", ~dead)]:
                use = take & valid & flag & select
                if use.sum() < 10:
                    continue
                row = dict(
                    scope=scope,
                    group=name,
                    status=status,
                    windows=use.sum(),
                    rounds=np.unique(ids[use]).size,
                    series=np.unique(series[use]).size,
                    fatal=dead[use].mean(),
                    both=((assist <= 64) & (direct <= 64))[use].sum(),
                    victim_side_win=won[use].mean(),
                )
                for key, lag in [("direct", direct), ("helper", assist)]:
                    q = lag[use]
                    for k in [6, 16, 32, 64]:
                        row[f"{key}_by_{k}"] = (q <= k).sum()
                    replied = use & (lag <= 64)
                    row[f"{key}_median_ticks"] = np.median(lag[replied]) if replied.any() else np.nan
                    row[f"{key}_win"] = won[replied].mean() if replied.any() else np.nan
                rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "returntiming.csv", index=False)
    print(
        out[(out.group == "all") | ((out.scope == "scored") & (out.status == "survived"))]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
