"""Describe realized trades after the first death in a development window. No prediction."""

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
    # One common cohort leaves two full seconds within the label cache.
    # Round end is absorbing. Exclude tied first deaths and posthumous killers.
    valid = (
        (first <= 192)
        & ((ticks == first[:, None]).sum(1) == 1)
        & (killer >= 0)
        & (killer // 5 != side)
        & live[row, killer.clip(min=0)]
        & (own >= 2)
    )
    r = row[valid]
    k = killer[r]
    responder = who[r, k]
    a = responder.clip(min=0)
    dt = ticks[r, k] - first[r]
    assert (dt > 0).all()
    # Require a distinct teammate alive immediately before the trade tick.
    trade = (
        (dt <= 128)
        & (responder >= 0)
        & (responder // 5 == side[r])
        & (responder != victim[r])
        & live[r, a]
        & (ticks[r, a] >= ticks[r, k])
    )
    gap = own[r] - enemy[r]
    out = dev.iloc[r][["series", "demo", "round", "seconds"]].copy()
    out["side"] = np.where(side[r] == 0, "T", "CT")
    out["balance"] = np.where(gap == 0, "equal", np.where(gap > 0, "ahead", "behind"))
    out["won"] = dev.win.to_numpy()[r] == (side[r] == 0)
    out["delay"] = np.where(trade, dt, 999)
    assert not out.duplicated(["series", "demo", "round", "seconds"]).any()
    return out


def main():
    data = events()
    rows = []
    for side in ("all", "T", "CT"):
        for balance in ("all", "ahead", "equal", "behind"):
            group = data[((side == "all") | (data.side == side)) & ((balance == "all") | (data.balance == balance))]
            for seconds in (1, 2):
                yes = group.delay <= 64 * seconds
                assert 0 < yes.sum() < len(group)
                rows.append(
                    dict(
                        side=side,
                        balance=balance,
                        seconds=seconds,
                        windows=len(group),
                        rounds=group.groupby(["series", "demo", "round"]).ngroups,
                        series=group.series.nunique(),
                        trades=yes.sum(),
                        trade_rate=yes.mean(),
                        wins_trade=group.won[yes].sum(),
                        wins_other=group.won[~yes].sum(),
                        win_rate_trade=group.won[yes].mean(),
                        win_rate_other=group.won[~yes].mean(),
                    )
                )
    table = pd.DataFrame(rows)
    for s in (1, 2):
        sub = table[table.seconds == s]
        detail = sub[(sub.side != "all") & (sub.balance != "all")]
        for col in ["windows", "trades", "wins_trade", "wins_other"]:
            assert detail[col].sum() == sub.iloc[0][col]
    print(table.round(4).to_string(index=False))
    table.to_csv(OUT / "tradeclock.csv", index=False)


if __name__ == "__main__":
    main()
