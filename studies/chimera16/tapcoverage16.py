"""Audit sampled 0→1 CT defuse transitions in postplant replay windows.

Join adjacent five-second caches by round and tick. Ignore left-censored
episodes, keep starts even when a previous attempt exists. A stop before
death or round end is only a cancellation proxy. Future labels only.
"""

import numpy as np
import pandas as pd
from defuseaudit16 import DEST, OUT, development, load_forecasts, round_limits


def main():
    dev = load_forecasts()[0]
    d, h, _, _ = development()
    n = len(dev)
    keys = ["series", "demo", "round"]
    np.testing.assert_array_equal(dev[keys + ["seconds"]], d.iloc[:n][keys + ["seconds"]])
    post = h[:n, -1, 0, 13] > 0
    active = np.load(DEST / "observed_local.npy", mmap_mode="r")[:n, -1, 5:, 3] > 0
    future = np.load(OUT / "defuseticks-local.npy", mmap_mode="r")[:n]
    limits = round_limits(dev)
    death = np.load(OUT / "outcomes-local.npz")["when"][:n]
    starts = dev.seconds.to_numpy(dtype=int) * 64
    records = []
    intervals = np.zeros(2, dtype=int)
    windows = []
    for k, rows in enumerate(dev.groupby(keys).indices.values()):
        ix = rows[post[rows]]
        if not len(ix):
            continue
        end = starts[ix[0]] + limits[ix[0]]
        assert (starts[ix] + limits[ix] == end).all()
        base = starts[ix].min()
        size = end - base + 1
        flags = np.zeros((size, 5), bool)
        seen = np.zeros(size, bool)
        live = np.zeros((size, 10), bool)
        for r in ix:
            off = starts[r] - base
            z = min(320, limits[r])
            t = np.arange(z + 1)
            state = np.vstack([active[r], future[r, :z]])
            alive = (h[r, -1, :, 5] > 0) & ((death[r] == 0) | (death[r] > t[:, None]))
            common = seen[off + t]
            np.testing.assert_array_equal(flags[off + t][common], state[common])
            np.testing.assert_array_equal(live[off + t][common], alive[common])
            flags[off + t] = state
            live[off + t] = alive
            seen[off + t] = True
            windows.append((k, starts[r], alive[0, :5].any(), not active[r].any(), z))
        row = dev.iloc[ix[0]]
        key = str(row.series) + "_" + row.demo + ".npz"
        with np.load(OUT / "tapclock_v2_local" / key) as cache:
            episode = cache[f"x{row['round']}"]
        gaps = np.flatnonzero((episode == 0).all((1, 2))) + size - len(episode)
        gaps = gaps[(gaps > 0) & (gaps < size - 1)]
        flags[gaps] |= flags[gaps - 1] & flags[gaps + 1] & seen[gaps, None]
        intervals += np.bincount(live[1:, :5].any(1)[seen[:-1] & seen[1:]].astype(int), minlength=2)
        onset = flags[1:] & ~flags[:-1] & (seen[:-1] & seen[1:])[:, None]
        for left, c in zip(*np.where(onset), strict=True):
            t = left + 1
            stop = t
            while stop < size and flags[stop, c]:
                stop += 1
            length = stop - t
            boundary = stop >= size - 1 or not seen[stop]
            died = stop < size and seen[stop] and not live[stop, c + 5]
            cancel = not boundary and not died
            records.append(
                dict(
                    key=k,
                    slot=c,
                    tick=t + base,
                    ts=live[t, :5].any(),
                    duration=length,
                    died=died,
                    cancel=cancel,
                    censored=boundary and not died,
                    series=dev.series.iloc[ix[0]],
                    follow=seen[t : min(t + 65, size)].sum() == 65,
                )
            )
    events = pd.DataFrame(records)
    assert not events.duplicated(["key", "slot", "tick"]).any()
    assert (events[["died", "cancel", "censored"]].sum(axis=1) == 1).all()
    w = pd.DataFrame(windows, columns=["key", "tick", "ts", "free", "duration"])
    rows = []
    for scope in ("all", "present", "absent"):
        a = events if scope == "all" else events[events.ts == (scope == "present")]
        b = w if scope == "all" else w[w.ts == (scope == "present")]
        for ticks in (8, 32, 65, 129):
            sustained = a.duration >= ticks
            rows.append(
                dict(
                    scope=scope,
                    ticks=ticks,
                    windows=len(b),
                    free=b.free.sum(),
                    full=(b.free & (b.duration == 320)).sum(),
                    intervals=intervals.sum() if scope == "all" else intervals[int(scope == "present")],
                    starts=len(a),
                    series=a.series.nunique(),
                    rounds=a.key.nunique(),
                    follow64=a.follow.sum(),
                    sustained=sustained.sum(),
                    cancel=(~sustained & a.cancel).sum(),
                    death=(~sustained & a.died).sum(),
                    censored=(~sustained & a.censored).sum(),
                    usable=(sustained | ~a.censored).sum(),
                    cancel_any=a.cancel.sum(),
                    death_any=a.died.sum(),
                    censored_any=a.censored.sum(),
                )
            )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "tapcoverage.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
