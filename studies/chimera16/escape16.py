"""Outcomes after surviving the first firearm hit tick. Realized groups only.

Record the earliest firearm reply, including replies after victim death,
then give a half-second landmark check where both endpoints must survive.
Round end is absorbing. No later deaths after round end enter the cache.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts


def main():
    dev, _, _ = load_forecasts()
    d, h, _, _ = development()
    n = len(dev)
    np.testing.assert_array_equal(dev.win, d.win[:n])
    live = h[:n, -1, :, 5] > 0
    with np.load(OUT / "outcomes-local.npz") as cache:
        damage = cache["damage"][:n]
        when = cache["when"][:n]
    labels = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")[:n]
    gun = labels[..., 0]
    death = np.where(when > 0, when, 999)
    pooled = np.where(damage > 0, damage, 999)
    np.testing.assert_array_equal(pooled, np.where(labels > 0, labels, 999).min(3))
    first = pooled.min((1, 2))
    opening = pooled == first[:, None, None]
    unique = (opening.sum((1, 2)) == 1) & (first <= 192)
    r, a, b = np.where(opening & unique[:, None, None] & (gun == pooled) & (labels[..., 1] != gun))
    t = first[r]
    survived = death[r, b] > t
    print("Unique firearm first, survived initial tick", len(r), survived.sum())
    r, a, b, t = (z[survived] for z in (r, a, b, t))
    assert live[r, a].all() and live[r, b].all()
    ids = np.arange(10)
    side = ids // 5 == b[:, None] // 5
    teammate = (side & live[r] & (ids != b[:, None]) & (death[r] > t[:, None])).any(1)
    delta = gun[r, :, a] - t[:, None]
    reply = np.where(side & live[r] & (delta > 0) & (delta <= 128) & (death[r] >= gun[r, :, a]), delta, 999)
    lag = reply.min(1)
    tied = ((reply == lag[:, None]).sum(1) > 1) & (lag < 999)
    self_first = reply.argmin(1) == b
    alive = death[r, b] > t + 128
    killed = death[r, a] <= t + 128
    won = dev.win.to_numpy()[r] == (b < 5)
    rows = []
    for name, eligible, horizon in (
        ("all", t > 0, 128),
        ("ally", teammate, 128),
        ("landmark", teammate & (death[r, b] > t + 32) & (death[r, a] > t + 32), 32),
    ):
        category = np.select([lag > horizon, tied, self_first], ["none", "tie", "self"], default="teammate")
        for key in np.unique(category[eligible]):
            use = eligible & (category == key)
            f = dev.iloc[r[use]]
            rows.append(
                dict(
                    sample=name,
                    reply=key,
                    windows=len(f),
                    rounds=f.groupby(["series", "demo", "round"]).ngroups,
                    series=f.series.nunique(),
                    victim_alive=alive[use].sum(),
                    victim_rate=alive[use].mean(),
                    attacker_dead=killed[use].sum(),
                    attacker_death_rate=killed[use].mean(),
                    victim_side_wins=won[use].sum(),
                    win_rate=won[use].mean(),
                    reply_after_victim_death=(
                        (lag[use] <= horizon) & (death[r[use], b[use]] < t[use] + lag[use])
                    ).sum(),
                )
            )
    table = pd.DataFrame(rows)
    assert table[table["sample"] == "all"].windows.sum() == len(r)
    print(table.round(4).to_string(index=False))
    table.to_csv(Path(__file__).parent / "development" / "escape.csv", index=False)


if __name__ == "__main__":
    main()
