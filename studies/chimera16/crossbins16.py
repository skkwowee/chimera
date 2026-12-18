"""Second-loss side by pre-cut potential sight outside the first killer-victim pair.
Both endpoints are removed for the main comparison. Edge-only sensitivity
retains links to other opponents involving either endpoint.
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

    attack_ally = live[r] & (ids // 5 == a[:, None] // 5) & (ids != a[:, None])
    eligible &= attack_ally.any(1)
    assert eligible.sum() == 1888
    event = s[r] - f[r] <= 128
    decided = event & (s[r] < t[r])
    same = order[r, 1] // 5 == b // 5
    frames = []
    for mode in ("endpoints", "edge"):
        left, right = ally.copy(), attack_ally.copy()
        if mode == "edge":
            left |= ids == b[:, None]
            right |= ids == a[:, None]
        links = left[:, :, None] & right[:, None, :]
        links[np.arange(len(r)), b, a] = False
        p = seen[r, -1] & links
        q = seen[r, -1].swapaxes(1, 2) & links
        forward = p.any((1, 2))
        reverse = q.any((1, 2))
        mutual = (p & q).any((1, 2))
        kind = np.select(
            [mutual, forward & reverse, forward, reverse],
            ["reciprocal", "separate_both", "victim_only", "killer_only"],
            default="none",
        )
        for time, cut in (("all", eligible), ("early", eligible & (f[r] <= 64)), ("late", eligible & (f[r] > 64))):
            total = 0
            for name in ("none", "victim_only", "killer_only", "reciprocal", "separate_both"):
                use = cut & (kind == name)
                total += use.sum()
                first_side = (use & decided & same).sum()
                opposite = (use & decided & ~same).sum()
                count = first_side + opposite
                frames.append(
                    dict(
                        mode=mode,
                        first=time,
                        sight=name,
                        windows=use.sum(),
                        series=dev.series.iloc[r[use]].nunique(),
                        victim_side_next=first_side,
                        killer_side_next=opposite,
                        killer_next=(use & decided & (order[r, 1] == a)).sum(),
                        tied=(use & event & ~decided).sum(),
                        none=(use & ~event).sum(),
                        same_given_next=first_side / count if count else np.nan,
                    )
                )
            assert total == cut.sum()
    table = pd.DataFrame(frames)
    assert (table.victim_side_next + table.killer_side_next + table.tied + table.none == table.windows).all()
    print(table.round(3).to_string(index=False))
    table.to_csv(Path(__file__).parent / "development" / "crossbins.csv", index=False)


if __name__ == "__main__":
    main()
