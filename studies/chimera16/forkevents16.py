"""Audit plant event availability for the development cohort only."""

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts
from objectives15 import DemoParser, sources


def main():
    d = load_forecasts()[0]
    ids = d.series.astype(str) + "/" + d.demo
    events = ["bomb_beginplant", "bomb_abortplant", "bomb_planted"]
    done = set()
    rows = []
    for path, name in sources():
        if name not in set(ids):
            continue
        assert name not in done
        done.add(name)
        data = dict(DemoParser(str(path)).parse_events(events))
        group = d.loc[ids == name, "map"].unique()
        assert len(group) == 1
        log = np.load(OUT.parent / "chimera15/clock_local" / (name.replace("/", "_") + ".npy"))
        row = dict(map=group[0], demos=1, clock_plants=np.isfinite(log[:, 0]).sum())
        for event in events:
            row[event] = len(data.get(event, []))
            row[event + "_demos"] = int(row[event] > 0)
        rows.append(row)
    assert done == set(ids)
    pd.DataFrame(rows).groupby("map").sum().to_csv(OUT / "forkevents.csv")


if __name__ == "__main__":
    main()
