"""Extract historical directed opponent spotting flags from development replays."""

import argparse

import numpy as np
import pandas as pd
from history16 import OUT, development

# isort: split
from eventclock15 import rounds
from objectives15 import DemoParser, sources

FIELD = "CCSPlayerPawn.m_bSpottedByMask"


def extract(path, rows, h):
    demo = DemoParser(str(path))
    starts = np.array([s for s, _ in rounds(demo)])
    now = starts[rows["round"].to_numpy() - 1] + 64 * rows.seconds.to_numpy()
    history = now[:, None] - 32 * np.arange(16, -1, -1)
    ticks = np.unique(np.r_[starts, history.ravel()])
    roster = demo.parse_ticks(["team_num", "health", FIELD], ticks=ticks.tolist())
    roster = roster[roster.team_num.isin([2, 3])].set_index(["tick", "steamid"])
    spots = np.zeros((*h.shape[:3], 10), bool)
    for k, ix in rows.groupby("round").indices.items():
        first = roster.loc[starts[k - 1]]
        order = [sorted(first.index[(first.team_num == side) & (first.health > 0)]) for side in (2, 3)]
        assert list(map(len, order)) == [5, 5]
        times, back = np.unique(history[ix].ravel(), return_inverse=True)
        state = roster.reindex(pd.MultiIndex.from_product([times, order[0] + order[1]]))
        select = back.reshape(len(ix), 17)
        hp = state.health.to_numpy().reshape(-1, 10)[select]
        np.testing.assert_array_equal(hp, h[ix, :, :, 5])
        ids = order[0] + order[1]
        # Source axis precedes target. The target's list contains the spotters.
        raw = np.array(
            [[p in group for p in ids] if isinstance(group, list) else [False] * 10 for group in state[FIELD]], bool
        )
        mask = raw.reshape(-1, 10, 10).transpose(0, 2, 1)[select]
        live = hp > 0
        sides = np.arange(10) // 5
        spots[ix] = mask & live[..., None] & live[:, :, None, :] & (sides[:, None] != sides)
        seq = ix[np.argsort(now[ix])]
        linked = np.diff(now[seq]) == 320
        np.testing.assert_array_equal(spots[seq[:-1][linked], -7:], spots[seq[1:][linked], :7])
    assert not spots[:, :, :5, :5].any() and not spots[:, :, 5:, 5:].any() and not spots[h[..., 5] <= 0].any()
    return spots


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true", help="Check the first development replay without saving")
    test = parser.parse_args().test
    d, h, _, _ = development()
    names = d.series.astype(str) + "/" + d.demo
    spots = np.zeros((*h.shape[:3], 10), bool)
    done = set()
    for path, name in sources():
        if test and name != names.iloc[0]:
            continue
        ix = np.flatnonzero(names == name)
        if not len(ix):
            continue
        assert name not in done
        cache = OUT / "spots_cache"
        cache.mkdir(exist_ok=True)
        dest = cache / (name.replace("/", "_") + ".npy")
        spots[ix] = np.load(dest) if dest.exists() else extract(path, d.iloc[ix], h[ix])
        if not test and not dest.exists():
            np.save(dest, spots[ix])
        done.add(name)
        print(len(done), names.nunique(), len(ix), "current links", spots[ix, -1].sum(), flush=True)
        if test:
            assert spots[ix].any()
            return
    assert done == set(names) and spots.any()
    np.save(OUT / "spots-local.npy", spots)


if __name__ == "__main__":
    main()
