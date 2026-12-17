"""Direct and indirect replies among consecutive opposing losses on equal rosters."""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts


def events():
    dev, _, _ = load_forecasts()
    d, h, _, _ = development()
    n = len(dev)
    np.testing.assert_array_equal(d.win[:n], dev.win)
    live = h[:n, -1, :, 5] > 0
    with np.load(OUT / "outcomes-local.npz") as cache:
        when = cache["when"][:n]
        who = cache["who"][:n]
    assert not ((when > 0) & ~live).any()
    assert when.max() <= 320 and who.max() < 10
    row = np.arange(n)
    ticks = np.where(when > 0, when, 999)
    first = ticks.min(1)
    victim = ticks.argmin(1)
    killer = who[row, victim]
    side = victim // 5
    counts = live.reshape(n, 2, 5).sum(2)
    own = counts[row, side]
    enemy = counts[row, 1 - side]
    # The first two deaths must be distinct in time, with no tied deaths.
    order = ticks.argsort(axis=1)
    second = order[:, 1]
    time2 = ticks[row, second]
    responder = who[row, second]
    valid = (
        (own == enemy)
        & (own >= 2)
        & (first < time2)
        & (time2 <= 320)
        & (time2 < ticks[row, order[:, 2]])
        & (second // 5 != side)
        & (killer >= 0)
        & (killer // 5 != side)
        & live[row, killer.clip(min=0)]
        & (responder >= 0)
        & (responder // 5 == side)
        & (responder != victim)
        & live[row, responder.clip(min=0)]
    )
    r = row[valid]
    assert (ticks[r, responder[r]] > time2[r]).all()
    out = dev.iloc[r][["series", "demo", "round", "seconds"]].copy()
    out["side"] = np.where(side[r] == 0, "T", "CT")
    out["won"] = dev.win.to_numpy()[r] == (side[r] == 0)
    out["direct"] = killer[r] == second[r]
    out["first"] = first[r]
    out["delay"] = time2[r] - first[r]
    assert not out.duplicated(["series", "demo", "round", "seconds"]).any()
    return out


def main():
    data = events()
    rows = []
    for cohort, subset in (("observed", data), ("complete_2s", data[(data["first"] <= 192) & (data.delay <= 128)])):
        for side in ("all", "T", "CT"):
            selected = subset if side == "all" else subset[subset.side == side]
            for label, lo, hi in (
                ("all", 0, 320),
                ("0-0.5", 0, 32),
                ("0.5-1", 32, 64),
                ("1-2", 64, 128),
                ("2-5", 128, 320),
            ):
                if cohort == "complete_2s" and lo >= 128:
                    continue
                g = selected[(selected.delay > lo) & (selected.delay <= hi)]
                direct = g[g.direct]
                other = g[~g.direct]
                rows.append(
                    dict(
                        cohort=cohort,
                        first_loss=side,
                        lag_seconds=label,
                        windows=len(g),
                        rounds=g.groupby(["series", "demo", "round"]).ngroups,
                        series=g.series.nunique(),
                        direct=len(direct),
                        other=len(other),
                        direct_share=g.direct.mean(),
                        direct_wins=direct.won.sum(),
                        other_wins=other.won.sum(),
                        direct_win_rate=direct.won.mean(),
                        other_win_rate=other.won.mean(),
                    )
                )
    t = pd.DataFrame(rows)
    for _, chunk in t.groupby(["cohort", "first_loss"]):
        for key in ["windows", "direct", "other", "direct_wins", "other_wins"]:
            assert chunk.iloc[0][key] == chunk.iloc[1:][key].sum()
    print(t.round(3).to_string(index=False))
    t.to_csv(OUT / "twoloss.csv", index=False)


if __name__ == "__main__":
    main()
