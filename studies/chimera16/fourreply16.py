"""Observed four-player sequences using the first recorded hit per directed pair.

Allow intervening events. Require distinct ticks across steps. Round end
is absorbing. Later repeat hits by the same pair cannot be reconstructed.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts


def main():
    d, h, _, _ = development()
    dev, _, _ = load_forecasts()
    n = len(dev)
    np.testing.assert_array_equal(d.win[:n], dev.win)
    live = h[:n, -1, :, 5] > 0
    with np.load(OUT / "outcomes-local.npz") as data:
        damage = data["damage"][:n]
        when = data["when"][:n]
    death = np.where(when > 0, when, 999)
    tick = np.where((damage > 0) & live[:, :, None] & (death[:, :, None] >= damage), damage, 999)
    first = tick.min((1, 2))
    unique = (tick == first[:, None, None]).sum((1, 2)) == 1
    r, a, b = np.where((tick == first[:, None, None]) & ((first <= 64) & unique)[:, None, None])
    t = first[r]
    ids = np.arange(10)
    teammates = (ids // 5 == b[:, None] // 5) & (ids != b[:, None])
    other = (ids // 5 == a[:, None] // 5) & (ids != a[:, None])
    alive = live[r] & (death[r] > t[:, None])
    eligible = (teammates & alive).any(1) & (other & alive).any(1) & (death[r, a] > t)
    second = tick[r, :, a]
    response = np.where(teammates & (second > t[:, None]) & (second <= t[:, None] + 128), second, 999)
    u = response.min(1)
    c = response.argmin(1)
    tied = (u < 999) & ((response == u[:, None]).sum(1) > 1)
    joined = eligible & (u < 999) & ~tied
    assert (u[joined] <= 192).all()
    opportunities = other & live[r] & (death[r] > u[:, None])
    ready = joined & (death[r, c] > u) & opportunities.any(1)
    third = tick[r, :, c]
    later = np.where(opportunities & (third > u[:, None]), third, 999).min(1)
    prior = ((third <= u[:, None]) & other).any(1)
    assert not ((later <= 320) & ~ready & joined).any()
    win = dev.win.to_numpy()[r] == (a < 5)
    p = np.load(OUT / "order-maps-local.npz")["behavior"][r]
    expected = np.where(a < 5, p, 1 - p)
    parity = live[r, :5].sum(1) == live[r, 5:].sum(1)
    rows = []
    for state, mask in (("all", t > 0), ("equal", parity)):
        groups = dict(
            first=t > 0,
            eligible=eligible,
            no_response=eligible & (u == 999),
            tie=eligible & tied,
            response=joined,
            unavailable=joined & ~ready,
            ready=ready,
            ready_no_prior=ready & ~prior,
        )
        for seconds in (1, 2):
            answer = later <= u + 64 * seconds
            for name, subset in (("ready", ready), ("ready_no_prior", ready & ~prior)):
                groups[f"{name}_hit_{seconds}s"] = subset & answer
                groups[f"{name}_miss_{seconds}s"] = subset & ~answer
        for label, index in groups.items():
            use = index & mask
            if not use.any():
                continue
            f = dev.iloc[r[use]]
            rows.append(
                dict(
                    rosters=state,
                    stage=label,
                    windows=len(f),
                    rounds=f.groupby(["series", "demo", "round"]).ngroups,
                    series=f.series.nunique(),
                    attacker_side_wins=win[use].sum(),
                    win_rate=win[use].mean(),
                    expected=expected[use].mean(),
                    residual=(win[use] - expected[use]).mean(),
                )
            )
    table = pd.DataFrame(rows)
    print(table.round(4).to_string(index=False))
    table.to_csv(Path(__file__).parent / "development" / "fourreply.csv", index=False)


if __name__ == "__main__":
    main()
