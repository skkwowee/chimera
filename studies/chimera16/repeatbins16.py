"""Repeat vs distinct credited killers when the first two losses are on one side.

Support uses forecast-time potential visibility of the opposing first endpoint.
Only unique losses credited to live opponents enter the repeat fraction.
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
    with np.load(OUT / "outcomes-local.npz") as data:
        when = data["when"][:n]
        who = data["who"][:n]
    ticks = np.where(when > 0, when, 999)
    assert not ((when > 0) & ~live).any()
    order = ticks.argsort(1)
    f, s, t = np.take_along_axis(ticks, order[:, :3], axis=1).T
    victim = order[:, 0]
    killer = who[np.arange(n), victim]
    keep = (f <= 192) & (f < s) & (killer >= 0) & (killer // 5 != victim // 5) & live[np.arange(n), killer.clip(min=0)]
    r = np.flatnonzero(keep)
    a, b = killer[r], victim[r]
    ids = np.arange(10)
    ally = live[r] & (ids // 5 == b[:, None] // 5) & (ids != b[:, None])
    eligible = ally.any(1)

    seen = np.load(OUT / "pastview-local.npz")["possible"]
    victim_support = (ally & seen[r, -1, :, a]).any(1)
    attack_ally = live[r] & (ids // 5 == a[:, None] // 5) & (ids != a[:, None])
    killer_support = (attack_ally & seen[r, -1, :, b]).any(1)
    delay = s[r] - f[r]
    second = order[r, 1]
    other = who[r, second]
    same = eligible & (second // 5 == b // 5) & (s[r] < t[r]) & (delay <= 128)
    assert same.sum() == 311
    credited = same & (other >= 0) & (other // 5 == a // 5) & live[r, other.clip(min=0)]
    repeat = credited & (other == a)
    distinct = credited & ~repeat
    won = dev.win.to_numpy()[r] == (a < 5)
    rows = []
    for label, scope in (
        ("all", eligible),
        ("equal", live[r, :5].sum(1) == live[r, 5:].sum(1)),
        ("choice", attack_ally.any(1)),
        ("victim_view", victim_support),
        ("no_victim_view", ~victim_support),
        ("killer_view", killer_support),
        ("no_killer_view", ~killer_support),
    ):
        for lo, hi in ((0, 128), (0, 32), (32, 64), (64, 96), (96, 128)):
            m = scope & (delay > lo) & (delay <= hi)
            p = repeat & m
            q = distinct & m
            n_obs = p.sum() + q.sum()
            rows.append(
                dict(
                    scope=label,
                    start=lo / 64,
                    end=hi / 64,
                    eligible=(scope & eligible).sum(),
                    same_side=(m & same).sum(),
                    series=dev.series.iloc[r[p | q]].nunique(),
                    repeat=p.sum(),
                    distinct=q.sum(),
                    repeat_share=p.sum() / n_obs if n_obs else np.nan,
                    repeat_wins=won[p].sum(),
                    distinct_wins=won[q].sum(),
                    repeat_win_rate=won[p].mean() if p.any() else np.nan,
                    distinct_win_rate=won[q].mean() if q.any() else np.nan,
                )
            )
    table = pd.DataFrame(rows)
    for _, group in table.groupby("scope"):
        for key in ["same_side", "repeat", "distinct", "repeat_wins", "distinct_wins"]:
            assert group[key].iloc[0] == group[key].iloc[1:].sum()
    print(table[(table.scope == "all") | (table.end == 2) & (table.start == 0)].round(4).to_string(index=False))
    table.to_csv(Path(__file__).parent / "development" / "repeatbins.csv", index=False)


if __name__ == "__main__":
    main()
