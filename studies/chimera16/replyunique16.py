"""Audit repeated first losses and series concentration in replybins16.

A visible teammate is defined at the cut against the opponent credited
with the future first loss. The subsequent death need not be caused by
that teammate. Counts and rate differences are descriptive only.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts


def extract():
    dev, _, _ = load_forecasts()
    d, h, _, _ = development()
    n = len(dev)
    keys = ["series", "demo", "round", "seconds"]
    np.testing.assert_array_equal(dev[keys], d.iloc[:n][keys])
    live = h[:n, -1, :, 5] > 0
    view = np.load(OUT / "pastview-local.npz")["possible"][:n, -1]
    data = np.load(OUT / "outcomes-local.npz")
    when, who = data["when"][:n], data["who"][:n]
    records = []
    for r in range(n):
        deaths = sorted((dt, j) for j, dt in enumerate(when[r]) if dt > 0)
        if not deaths or deaths[0][0] > 192 or (len(deaths) > 1 and deaths[0][0] == deaths[1][0]):
            continue
        tick, b = deaths[0]
        a = who[r, b]
        if a < 0 or a // 5 == b // 5 or not live[r, a]:
            continue
        helpers = [c for c in np.flatnonzero(live[r]) if c // 5 == b // 5 and c != b]
        if not helpers:
            continue
        delay = 999
        if len(deaths) > 1 and deaths[1][1] == a and (len(deaths) == 2 or deaths[1][0] != deaths[2][0]):
            delay = deaths[1][0] - tick
        records.append(
            dict(
                **dev.iloc[r][keys].to_dict(), tick=int(tick), victim=b, visible=view[r, helpers, a].any(), delay=delay
            )
        )
    table = pd.DataFrame(records)
    table["absolute"] = table.seconds * 64 + table.tick
    return table.sort_values(keys)


def summarize(frame, selection, horizon):
    groups = frame.assign(event=frame.delay <= horizon).groupby(["series", "visible"]).event.agg(["sum", "size"])
    visible = groups.xs(True, level=1).reindex(frame.series.unique(), fill_value=0)
    hidden = groups.xs(False, level=1).reindex(visible.index, fill_value=0)
    both = (visible["size"] > 0) & (hidden["size"] > 0)
    differences = visible["sum"][both] / visible["size"][both] - hidden["sum"][both] / hidden["size"][both]

    def leave(g):
        return (g["sum"].sum() - g["sum"]) / (g["size"].sum() - g["size"])

    loo = leave(visible) - leave(hidden)
    vis = visible.sum()
    hid = hidden.sum()
    return dict(
        selection=selection,
        seconds=horizon / 64,
        windows=len(frame),
        visible=vis["size"],
        hidden=hid["size"],
        visible_events=vis["sum"],
        hidden_events=hid["sum"],
        visible_rate=vis["sum"] / vis["size"],
        hidden_rate=hid["sum"] / hid["size"],
        shared_series=both.sum(),
        higher_series=(differences > 0).sum(),
        event_series=(visible["sum"] > 0).sum(),
        max_visible_per_series=visible["size"].max(),
        max_events_per_series=visible["sum"].max(),
        mean_series_gap=differences.mean(),
        loo_min_gap=loo.min(),
        loo_max_gap=loo.max(),
        loo_positive=(loo > 0).sum(),
    )


def main():
    raw = extract()
    rounds = ["series", "demo", "round"]
    unique = raw.drop_duplicates([*rounds, "absolute", "victim"])
    assert not unique.duplicated([*rounds, "victim"]).any()
    sets = dict(
        raw=raw,
        unique=unique,
        first_per_round=unique.drop_duplicates(rounds),
        first_second=unique[unique.tick <= 64],
        later=unique[unique.tick > 64],
    )
    rows = [summarize(frame, name, t) for name, frame in sets.items() for t in (32, 128)]
    report = pd.DataFrame(rows)
    folder = Path(__file__).with_name("development")
    reference = pd.read_csv(folder / "replybins.csv")
    for row in rows[:2]:
        for kind in ("visible", "hidden"):
            match = reference[
                (reference.group == kind) & (reference.lag_start == 0) & (reference.lag_end == row["seconds"])
            ].iloc[0]
            assert match.windows == row[kind] and match.credited == row[kind + "_events"]
    print(report.to_string(index=False))
    report.to_csv(folder / "replyunique.csv", index=False)


if __name__ == "__main__":
    main()
