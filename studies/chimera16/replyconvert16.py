"""First killer's team conversion after a second opposing casualty within two seconds.

Group by earliest extra casualty on victim side. A trade means the initial
killer dies to a teammate of the initial victim, regardless of intervening
events. The pre-state forecast is frozen OOF. All contrasts descriptive.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from replyedge16 import I, J
from replyjoint16 import targets


def sample():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    first, cls = targets(h)
    r, e = np.where(first[:n, :50])
    v = J[e]
    a = I[e]
    live = h[r, -1, :, 5] > 0
    own = np.arange(10) // 5 == a[:, None] // 5
    can = (live & ~own).sum(1) > 1
    r, v, a, live, own = [z[can] for z in (r, v, a, live, own)]
    assert len(r) == 2003
    data = np.load(OUT / "outcomes-local.npz")
    ticks = data["when"][r]
    lag = ticks - data["when"][r, v, None]
    extra = (~own) & (lag > 0) & (lag <= 128)
    local = (cls[r] - 1) % 4
    np.testing.assert_array_equal(local % 2, extra.any(1))
    earliest = np.where(extra, lag, 999).min(1)
    next_mask = extra & (lag == earliest[:, None])
    second = next_mask.argmax(1)
    actor = data["who"][r, second]
    credit = np.select(
        [~extra.any(1), next_mask.sum(1) > 1, actor == a, (actor >= 0) & (actor // 5 == a // 5)],
        ["none", "tied", "same", "other"],
        default="uncredited",
    )
    trade = local >= 2
    margin = (own & live).sum(1) - (~own & live).sum(1)
    pre = np.load(OUT / "forkmix-teams-local.npz")["both"][r]
    team_t = a < 5
    forecast = np.where(team_t, pre, 1 - pre)
    win = np.where(team_t, d.win.to_numpy()[r], 1 - d.win.to_numpy()[r])
    phase = np.where(h[r, -1, 0, 13] > 0, "post", "pre")
    manpower = np.select([margin < 0, margin > 0], ["behind", "ahead"], default="even")
    trade_tick = lag[np.arange(len(r)), a]
    frame = dev.iloc[r][["series", "demo", "round", "seconds"]].copy()
    frame["absolute"] = frame.seconds * 64 + data["when"][r, v]
    frame["victim"] = v
    assert not frame.duplicated(["series", "demo", "round", "absolute", "victim"]).any()
    return frame.assign(
        credit=credit,
        trade=trade,
        win=win,
        forecast=forecast,
        excess=win - forecast,
        phase=phase,
        manpower=manpower,
        side=np.where(team_t, "T", "CT"),
        state=np.char.add(np.char.add(phase, "_"), manpower),
        risk=np.select([forecast < 0.35, forecast > 0.65], ["low", "high"], default="middle"),
        extras=extra.sum(1),
        ally_losses=(own & (lag > 0) & (lag <= 128)).sum(1),
        trade_before=trade & (trade_tick < earliest) & extra.any(1),
        trade_tied=trade & (trade_tick == earliest),
        clean=(extra.sum(1) == 1) & ((own & (lag > 0) & (lag <= 128)).sum(1) == trade.astype(int)),
    )


def main():
    f = sample()
    rows = []
    for label, s in [("all", f), ("isolated", f[f.clean])]:
        for strat in ["overall", "phase", "side", "manpower", "state", "risk"]:
            for level, g in [("all", s)] if strat == "overall" else s.groupby(strat):
                for (credit, trade), part in g.groupby(["credit", "trade"]):
                    rows.append(
                        dict(
                            scope=label,
                            stratum=strat,
                            level=level,
                            killer=credit,
                            trade=trade,
                            events=len(part),
                            series=part.series.nunique(),
                            wins=part.win.sum(),
                            rate=part.win.mean(),
                            forecast=part.forecast.mean(),
                            excess=part.excess.mean(),
                            trade_before=part.trade_before.sum(),
                            tied_tick=part.trade_tied.sum(),
                            more_than_one=(part.extras > 1).sum(),
                            ally_losses=part.ally_losses.sum(),
                        )
                    )
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "replyconvert.csv", index=False)
    print(
        result[
            (result.stratum == "overall")
            | ((result.scope == "all") & (result.stratum == "manpower") & (result.killer != "none"))
        ]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
