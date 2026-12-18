"""First killer team's win residual by observed second loss through forecast +5s.

As in fallpair16, exclude tied first or second losses. Keep unresolved second
credits separate. Outcome-conditioned development summaries, never predictors.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts


def main():
    dev = load_forecasts()[0]
    n = len(dev)
    d, h, _, _ = development()
    np.testing.assert_array_equal(dev.win, d.win[:n])
    live = h[:n, -1, :, 5] > 0
    with np.load(OUT / "outcomes-local.npz") as data:
        when = data["when"][:n]
        who = data["who"][:n]
    assert when.max() <= 320 and not ((when > 0) & ~live).any()
    ticks = np.where(when > 0, when, 999)
    order = ticks.argsort(1)[:, :3]
    f, s, t = np.take_along_axis(ticks, order, 1).T
    b, c = order[:, :2].T
    a, k = np.take_along_axis(who, order[:, :2], 1).T
    r = np.arange(n)
    first = (f < s) & (a >= 0) & (a // 5 != b // 5) & live[r, a.clip(min=0)]
    keep = first & ((s < t) | (s == 999))
    second = (k >= 0) & (k // 5 != c // 5) & live[r, k.clip(min=0)] & (ticks[r, k.clip(min=0)] > s)
    role = np.select(
        [s == 999, ~second, k == a, c // 5 == b // 5, c == a],
        ["none", "unresolved", "repeat", "teammate", "traded"],
        default="counter",
    )
    pred = np.load(OUT / "fallcredit-maps-local.npz")["pred"][:n]
    expected = np.where(a < 5, pred, 1 - pred)
    won = dev.win.to_numpy() == (a < 5)
    margin = (live[:, :5].sum(1) - live[:, 5:].sum(1)) * np.where(a < 5, 1, -1)
    rows = []
    for start, end in [(0, 5), (0, 1), (1, 3), (3, 5)]:
        for name, m in [("all", keep), ("equal", margin == 0), ("ahead", margin > 0), ("behind", margin < 0)]:
            scope = keep & m & (f > start * 64) & (f <= end * 64)
            for label in np.unique(role[scope]):
                use = scope & (role == label)
                rows.append(
                    dict(
                        start=start,
                        end=end,
                        balance=name,
                        role=label,
                        windows=use.sum(),
                        series=dev.series[use].nunique(),
                        wins=won[use].sum(),
                        win_rate=won[use].mean(),
                        incumbent=expected[use].mean(),
                        residual=(won[use] - expected[use]).mean(),
                    )
                )
    table = pd.DataFrame(rows)
    assert table.windows.sum() == 4 * keep.sum()
    print("Excluded tied seconds:", (first & ~keep).sum())
    print(
        table[(table.balance == "all") | ((table.start == 0) & (table.end == 5) & (table.balance == "equal"))]
        .round(4)
        .to_string(index=False)
    )
    table.to_csv(OUT / "secondroles.csv", index=False)


if __name__ == "__main__":
    main()
