"""Test whether the orientation contrast survives pretrend and concurrent-contact controls."""

import sys

import numpy as np
import pandas as pd
from cuecheck16 import devlinks, observations
from history16 import DEST, OUT, development, load_forecasts

# isort: split
from firstweight15 import interval
from swing15 import weights


def main():
    dev, _, _ = load_forecasts()
    _, h, _, _ = development()
    n = len(dev)
    links = np.zeros((n, 17, 10, 10), bool)
    links[:, 1:] = np.load(DEST / "contact_local.npy", mmap_mode="r")[:n] > 0
    spot = "--spot" in sys.argv
    if spot:
        links = devlinks(dev)
    z = observations(h[:n], links)
    rows = []
    for role, g in z.groupby("role"):
        tight = (abs(g.aim) <= 0.1) & (abs(g.range_gap) <= 0.25) & (abs(g.pre) < 0.03)
        for name, mask in dict(tight=tight, without_contact=~g.same_hit, both=tight & ~g.same_hit).items():
            data = g[mask]
            table = data.groupby("i")[["pre", "post", "movement"]].mean()
            frame = dev.iloc[table.index]
            w = weights(frame)
            for metric, v in dict(after=table.post, change=table.post - table.pre, move=table.movement).items():
                rows.append(
                    dict(
                        role=role,
                        sample=name,
                        metric=metric,
                        pairs=len(data),
                        windows=len(frame),
                        **interval(frame, w, v.to_numpy()),
                    )
                )
    t = pd.DataFrame(rows)
    print(t.round(6).to_string(index=False))
    t.to_csv(OUT / ("spotstrict.csv" if spot else "cuestrict.csv"), index=False)


if __name__ == "__main__":
    main()
