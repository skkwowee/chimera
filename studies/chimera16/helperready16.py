"""Potential helper replies by forecast-time held class, recent reload and sight."""

from pathlib import Path

import numpy as np
import pandas as pd
from convert16 import I, J, outcomes
from history16 import OUT, development, load_forecasts
from perception16 import channels


def main():
    d, h, _, _ = development()
    dev, _, _ = load_forecasts()
    n = len(dev)
    np.testing.assert_array_equal(dev.win, d.win[:n])
    live = h[:, -1, :, 5] > 0
    mass, _ = outcomes(live[:, I] & live[:, J], 192)
    r, e = np.where(mass[:n] == 1)
    a, b = I[e], J[e]
    ids = np.arange(10)
    eligible = live[r] & (ids // 5 == b[:, None] // 5) & (ids != b[:, None])
    ix, c = np.where(eligible)
    row = r[ix]
    with np.load(OUT / "outcomes-local.npz") as cache:
        hit = cache["damage"]
        tick = hit[r, a, b]
        assert ((tick >= 1) & (tick <= 192)).all()
        delay = hit[row, c, a[ix]] - tick[ix]
        death = cache["when"][row, c]
    seen = channels(h, True)["unimpaired"][row, 1, c, a[ix]]
    state = np.load(OUT / "readystate-local.npy", mmap_mode="r")
    assert state.shape == (*h[:, -5:, :, 5].shape, 3)
    kind = state[row, -1, c, 0]
    flags = state[row, :, c, 2]
    assert np.isin(kind, np.arange(6)).all() and np.isin(flags, [-1, 0, 1]).all()
    reload = np.select(
        [flags[:, -1] == 1, (flags[:, :-1] == 1).any(1), (flags < 0).any(1)],
        ["current", "earlier", "missing"],
        default="none",
    )
    classes = np.array(["unknown", "knife", "utility", "objective", "sniper", "other"])[kind]
    records = []
    for horizon in (32, 128):
        yes = (delay > 0) & (delay <= horizon)
        hit_live = yes & ((death == 0) | (death >= tick[ix] + delay))
        frame = pd.DataFrame(
            dict(
                row=row,
                series=dev.series.to_numpy()[row],
                held=classes,
                reload=reload,
                visibility=np.where(seen, "visible", "hidden"),
                reply=yes,
                live_reply=hit_live,
            )
        )
        for keys in (
            ["visibility"],
            ["held", "visibility"],
            ["reload", "visibility"],
            ["held", "reload", "visibility"],
        ):
            for _key, group in frame.groupby(keys):
                records.append(
                    dict(
                        seconds=horizon / 64,
                        held="all" if "held" not in keys else group.held.iloc[0],
                        reload="all" if "reload" not in keys else group.reload.iloc[0],
                        visibility=group.visibility.iloc[0],
                        opportunities=len(group),
                        windows=group.row.nunique(),
                        series=group.series.nunique(),
                        replies=group.reply.sum(),
                        live_replies=group.live_reply.sum(),
                        rate=group.reply.mean(),
                    )
                )
    t = pd.DataFrame(records)
    summary = t[(t.seconds == 2) & ((t.held == "all") | (t.reload == "all"))]
    print(summary.round(4).to_string(index=False))
    for col in ("held", "reload"):
        assert summary[summary[col] != "all"].opportunities.sum() == len(row)
    t.to_csv(Path(__file__).parent / "development" / "helperready.csv", index=False)


if __name__ == "__main__":
    main()
