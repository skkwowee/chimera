"""Describe five-second first losses on equal rosters and similar aggregate HP."""

from pathlib import Path

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from order16 import sequence


def main():
    dev, _, _ = load_forecasts()
    d, h, _, _ = development()
    n = len(dev)
    np.testing.assert_array_equal(dev.win, d.win[:n])
    hp = h[:n, -1, :, 5]
    live = hp > 0
    kind, ammo, reload = np.load(OUT / "readystate-local.npy")[:n, -1].transpose(2, 0, 1)
    ready = (kind >= 4) & (ammo > 0) & (reload == 0) & live

    def gap(x):
        return x[:, :5].sum(1) - x[:, 5:].sum(1)

    difference = gap(ready)
    hp_gap = gap(hp * live)
    equal = gap(live) == 0
    t_more = difference > 0
    winner = dev.win.to_numpy() == t_more
    lost = (h[:n, -5, :, 5] > 0) & ~live
    recent = lost.any(1)
    seq = sequence()[:n]
    t_first = np.isin(seq, [1, 3, 4])
    ct_first = np.isin(seq, [2, 5, 6])
    decided = t_first | ct_first
    favored = decided & (t_first != t_more)
    rows = []
    for tolerance in (0, 25, 50):
        use = equal & (abs(hp_gap) <= tolerance) & (difference != 0)
        for side, group in (("all", use), ("T", use & t_more), ("CT", use & ~t_more)):
            for period, mask in (("all", group), ("none", group & ~recent), ("any", group & recent)):
                if not mask.any():
                    continue
                g = dev[mask]
                chosen = mask & decided
                count = chosen.sum()
                rows.append(
                    dict(
                        max_hp_gap=tolerance,
                        more_ready=side,
                        loss_last_2s=period,
                        windows=len(g),
                        rounds=g.groupby(["series", "demo", "round"]).ngroups,
                        series=g.series.nunique(),
                        no_loss=(seq[mask] == 0).sum(),
                        ambiguous=(seq[mask] == 7).sum(),
                        more_ready_lost=(chosen & ~favored).sum(),
                        less_ready_lost=favored[mask].sum(),
                        favorable_share=favored[chosen].mean() if count else np.nan,
                        wins=winner[mask].sum(),
                        win_rate=winner[mask].mean(),
                    )
                )
    t = pd.DataFrame(rows)
    assert (t.windows == t.no_loss + t.ambiguous + t.more_ready_lost + t.less_ready_lost).all()
    print(t.round(4).to_string(index=False))
    t.to_csv(Path(__file__).parent / "development" / "readybalance.csv", index=False)


if __name__ == "__main__":
    main()
