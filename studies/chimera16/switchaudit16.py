"""Count consecutive unique opposing sight proxies on the same target.

Each opportunity is one target at a pair of adjacent half-second frames.
An observer change can reflect a death, not a coordinated handoff.
Aggregating all eight transitions can count the same target repeatedly.
These counts are descriptive and use only development history.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts


def main():
    dev, _, _ = load_forecasts()
    d, h, _, _ = development()
    n = len(dev)
    keys = ["series", "demo", "round", "seconds"]
    np.testing.assert_array_equal(d.iloc[:n][keys], dev[keys])
    live = h[:n, -9:, :, 5] > 0
    view = np.load(OUT / "pastview-local.npz")["possible"][:n]
    side = np.arange(10) // 5
    sight = view & (side[:, None] != side)
    assert not (sight & ~(live[..., None] & live[:, :, None, :])).any()
    counts = sight.sum(2)
    unique = counts == 1
    observer = sight.argmax(2)
    r, k, target = np.where(unique[:, :-1] & unique[:, 1:])
    a = observer[r, k, target]
    b = observer[r, k + 1, target]
    assert (a // 5 == b // 5).all() and (a // 5 != target // 5).all()
    assert live[r, k, b].all()
    dead = ~live[r, k + 1, a]
    switch = a != b
    assert not (dead & ~switch).any()
    assert live[r, k, target].all() and live[r, k + 1, target].all()
    stable = (live[r, k] == live[r, k + 1]).all(1)
    choices = (live[r, k + 1] & (side == a[:, None] // 5)).sum(1) >= 2
    still_live = live[r, -1, a] & live[r, -1, b] & live[r, -1, target]
    rows = []
    for step in range(8, -1, -1):
        selected = k == step if step < 8 else np.ones(len(k), bool)
        for group, mask in (
            ("all", selected),
            ("observer_survived", selected & ~dead),
            ("stable_roster", selected & stable),
            ("choice", selected & ~dead & choices),
            ("all_three_live_at_cut", selected & still_live),
        ):
            changed = mask & switch
            lost = mask & dead
            rows.append(
                dict(
                    end_seconds_before_cut=(7 - step) / 2 if step < 8 else "pooled",
                    group=group,
                    opportunities=mask.sum(),
                    same=(mask & ~switch).sum(),
                    switches=changed.sum(),
                    switch_rate=changed.sum() / mask.sum(),
                    first_observer_died=lost.sum(),
                    death_fraction_of_switches=lost.sum() / changed.sum() if changed.any() else 0,
                    windows=len(np.unique(r[mask])),
                    switch_windows=len(np.unique(r[changed])),
                    switch_series=dev.series.iloc[r[changed]].nunique(),
                    switch_targets=len(set(zip(r[changed], target[changed], strict=True))),
                )
            )
    report = pd.DataFrame(rows)
    assert (report.same + report.switches == report.opportunities).all()
    for _, g in report.groupby("group"):
        for field in ("opportunities", "same", "switches", "first_observer_died"):
            assert g[field].iloc[0] == g[field].iloc[1:].sum()
    print(report.iloc[:5].to_string(index=False))
    print(report.iloc[5:10].to_string(index=False))
    report.to_csv(Path(__file__).with_name("development") / "switchaudit.csv", index=False)


if __name__ == "__main__":
    main()
