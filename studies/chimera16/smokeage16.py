"""Directed damage over one second by age of a single geometric smoke crossing."""

from pathlib import Path

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from perception16 import channels
from smokerays16 import crosses


def ages(dev, x, visit=None):
    count = np.zeros((len(dev), 10, 10), int)
    age = np.zeros_like(count)
    for (series, demo), ix in dev.groupby(["series", "demo"]).indices.items():
        with np.load(OUT / "smokecenters_local" / f"{series}_{demo}.npz") as cache:
            table = dict(cache)
        for k, positions in dev.iloc[ix].groupby("round").indices.items():
            start, stop = table["rounds"][k - 1]
            events = sorted(
                (tick, kind, key, xyz)
                for kind in ("start", "end")
                for tick, key, *xyz in table[kind]
                if start <= tick <= stop
            )
            events.reverse()
            active = {}
            rows = ix[positions]
            now = start + dev.seconds.to_numpy()[rows] * 64
            for pos in np.argsort(now):
                r = rows[pos]
                t = now[pos]
                while events and events[-1][0] <= t:
                    tick, kind, key, xyz = events.pop()
                    if kind == "start":
                        active[key] = (tick, xyz)
                    else:
                        active.pop(key, None)
                for tick, xyz in active.values():
                    if t - tick < 23 * 64:
                        mask = crosses(x[r], [xyz])
                        age[r, mask] = int(t - tick)
                        count[r] += mask
                        if visit is not None and mask.any():
                            visit(r, t, tick, xyz, mask)
    return count, age


def main():
    dev, _, _ = load_forecasts()
    d, h, _, _ = development()
    n = len(dev)
    np.testing.assert_array_equal(dev.win, d.win[:n])
    info = channels(h, True)
    count, age = ages(dev, h[:n, -1])
    np.testing.assert_array_equal(count > 0, info["smoke"][:n, -1])
    side = np.arange(10) // 5
    base = info["available"][:n, -1] & (side[:, None] != side) & (info["flash"][:n, -1, :, None] <= 0)
    damage = np.load(OUT / "outcomes-local.npz")["damage"][:n]
    rows = []
    for name, mask in (
        ("clear", count == 0),
        ("single", count == 1),
        ("multiple", count >= 2),
        *(
            (f"{lo}-{hi}", (count == 1) & (age >= 64 * lo) & (age < 64 * hi))
            for lo, hi in ((0, 1), (1, 5), (5, 15), (15, 18), (18, 23))
        ),
    ):
        r, a, b = np.where(base & mask)
        tick = damage[r, a, b]
        hits = (tick > 0) & (tick <= 64)
        rows.append(
            dict(
                seconds=name,
                pairs=len(r),
                windows=np.unique(r).size,
                series=dev.series.iloc[r].nunique(),
                hits=hits.sum(),
                rate=hits.mean() if len(r) else np.nan,
                hits_half=(hits & (tick <= 32)).sum(),
            )
        )
    t = pd.DataFrame(rows)
    for key in ("pairs", "hits", "hits_half"):
        assert t.iloc[1][key] == t.iloc[3:][key].sum()
    print(t.round(4).to_string(index=False))
    t.to_csv(Path(__file__).parent / "development" / "smokeage.csv", index=False)


if __name__ == "__main__":
    main()
