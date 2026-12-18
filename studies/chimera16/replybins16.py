"""Competing second deaths after a unique initial opposing loss within three seconds.

The support group uses forecast-time visibility and readiness of the victim's
live teammates toward the eventual credited opponent. This conditions on
future identities. Same-tick second deaths are retained as ambiguous.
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
    kind, clip, reload = np.load(OUT / "readystate-local.npy")[r, -1].transpose(2, 0, 1)
    ready = ally & (kind >= 4) & (clip > 0) & (reload == 0)
    view = ally & np.load(OUT / "pastview-local.npz")["possible"][r, -1, :, a]
    visible = view.any(1)
    prepared = (view & ready).any(1)
    delay = s[r] - f[r]
    second = order[r, 1]
    direct = second == a
    same = second // 5 == b // 5
    opposite = (~same) & (~direct)
    ties = s[r] == t[r]
    assert not (same & direct).any()
    cases = dict(
        eligible=eligible,
        visible=visible,
        visible_ready=prepared,
        visible_unready=visible & ~prepared,
        hidden=eligible & ~visible,
        hidden_ready=~visible & ready.any(1),
        hidden_unready=eligible & ~visible & ~ready.any(1),
    )
    rows = []
    for name, mask in cases.items():
        total = mask.sum()
        for lo, hi in ((0, 128), (0, 32), (32, 64), (64, 96), (96, 128)):
            risk = mask & (delay > lo)
            event = risk & (delay <= hi)
            unique = event & ~ties
            values = [(unique & x).sum() for x in (direct, opposite, same)]
            assert sum(values) + (ties & event).sum() == event.sum()
            rows.append(
                dict(
                    group=name,
                    lag_start=lo / 64,
                    lag_end=hi / 64,
                    windows=total,
                    series=dev.series.iloc[r[mask]].nunique(),
                    at_risk=risk.sum(),
                    credited=values[0],
                    other_opponent=values[1],
                    same_side=values[2],
                    ambiguous=(ties & event).sum(),
                    no_second=(risk & ~event).sum(),
                    credited_rate=values[0] / total if total else np.nan,
                )
            )
    table = pd.DataFrame(rows)
    for _, g in table.groupby("group"):
        for key in ("credited", "other_opponent", "same_side", "ambiguous"):
            assert g[key].iloc[0] == g[key].iloc[1:].sum()
    print(
        table[
            table.group.isin(["eligible", "visible", "visible_ready", "hidden"])
            | (table.lag_end - table.lag_start == 2)
        ]
        .round(4)
        .to_string(index=False)
    )
    table.to_csv(Path(__file__).parent / "development" / "replybins.csv", index=False)


if __name__ == "__main__":
    main()
