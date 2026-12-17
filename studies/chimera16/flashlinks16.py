"""Latest directed flash ages [window, thrower, recipient] ticks, -1 absent.

Infer links from zero to positive duration on the
exact tick of a unique detonation. Overlapping flashes can be missed.
Preserve self and team edges.
"""

import sys

import numpy as np
import pandas as pd
from history16 import OUT, development

# isort: split
from eventclock15 import rounds
from objectives15 import DemoParser, sources


def ages(now, events):
    result = np.full((len(now), 10, 10), -1, np.int16)
    for t, a, b in sorted(events):
        delta = now - t
        take = (delta >= 0) & (delta <= 128)
        result[take, a, b] = delta[take]
    for tick, matrix in zip(now, result, strict=True):
        expected = {}
        for t, a, b in events:
            if tick - 128 <= t <= tick:
                expected[a, b] = min(expected.get((a, b), 129), tick - t)
        assert expected == {(a, b): matrix[a, b] for a, b in zip(*np.where(matrix >= 0), strict=True)}
    return result


def extract(path, rows, h):
    demo = DemoParser(str(path))
    pairs = rounds(demo)
    starts = np.array([s for s, _ in pairs])
    now = starts[rows["round"].to_numpy() - 1] + 64 * rows.seconds.to_numpy()
    events = pd.DataFrame(demo.parse_event("flashbang_detonate"))
    if events.empty:
        events = pd.DataFrame(columns=["tick"])
    det = events.tick.to_numpy(dtype=int)
    times = now[:, None] - 32 * np.arange(4, -1, -1)
    ticks = np.unique(np.r_[starts, times.ravel(), det - 1, det])
    roster = demo.parse_ticks(["team_num", "health", "flash_duration"], ticks=ticks.tolist())
    roster = roster[roster.team_num.isin([2, 3])].set_index(["tick", "steamid"])
    result = np.full((len(rows), 10, 10), -1, np.int16)
    for k, ix in rows.groupby("round").indices.items():
        s, e = pairs[k - 1]
        first = roster.loc[s]
        order = [sorted(first.index[(first.team_num == side) & (first.health > 0)]) for side in (2, 3)]
        assert list(map(len, order)) == [5, 5]
        ids = order[0] + order[1]
        hp = roster.health.reindex(pd.MultiIndex.from_product([times[ix].ravel(), ids]))
        np.testing.assert_array_equal(hp.to_numpy().reshape(-1, 5, 10), h[ix, -5:, :, 5])
        links = []
        ev = events[(events.tick >= s) & (events.tick <= e)]
        ev = ev[~ev.tick.duplicated(keep=False)]
        for row in ev.itertuples():
            t = int(row.tick)
            if not ((now[ix] >= t) & (now[ix] <= t + 128)).any():
                continue
            # Spectators, disconnected users and missing IDs cannot be attributed.
            if pd.isna(row.user_steamid) or int(row.user_steamid) not in ids:
                continue
            if t == s:
                continue
            a = ids.index(int(row.user_steamid))
            index = pd.MultiIndex.from_product([[t - 1, t], ids])
            before, after = roster.flash_duration.reindex(index).to_numpy().reshape(2, 10)
            links.extend((t, a, b) for b in np.flatnonzero((before == 0) & (after > 0)))
        result[ix] = ages(now[ix], links)
    return result, True


def main():
    sample = "--test" in sys.argv
    check = ages(np.array([128]), [(0, 1, 0), (128, 0, 1), (129, 1, 2), (-1, 2, 1), (100, 0, 1)])
    assert check[0, 1, 0] == 128 and check[0, 0, 1] == 0 and (check >= 0).sum() == 2
    d, h, _, _ = development()
    names = d.series.astype(str) + "/" + d.demo
    result = np.full((len(d), 10, 10), -1, np.int16)
    proxy = np.zeros(len(d), bool)
    cache = OUT / "flashlinks_cache"
    cache.mkdir(exist_ok=True)
    done = set()
    for path, name in sources():
        if sample and name != names.iloc[0]:
            continue
        ix = np.flatnonzero(names == name)
        if not len(ix):
            continue
        assert name not in done
        dest = cache / (name.replace("/", "_") + ".npz")
        if dest.exists():
            with np.load(dest) as saved:
                if not bool(saved["proxy"]):
                    dest = dest.with_suffix(".onset.npz")
        if not dest.exists():
            data, fallback = extract(path, d.iloc[ix], h[ix])
            np.savez(dest, age=data, proxy=fallback)
        with np.load(dest) as saved:
            result[ix], proxy[ix] = saved["age"], saved["proxy"]
        done.add(name)
        present = result[ix] >= 0
        print(
            len(done),
            names.nunique(),
            "proxy",
            proxy[ix[0]],
            "edges",
            present.sum(),
            "opposing",
            present[:, :5, 5:].sum() + present[:, 5:, :5].sum(),
            "age0",
            (result[ix] == 0).sum(),
            flush=True,
        )
        if sample:
            assert present.any()
            return
    assert done == set(names)
    np.savez(OUT / "flashlinks-local.npz", age=result, proxy=proxy)


if __name__ == "__main__":
    main()
