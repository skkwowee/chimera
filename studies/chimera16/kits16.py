"""Extract historical per-player defuse kit possession from development replays."""

import argparse

import numpy as np
import pandas as pd
from history16 import OUT, development

# isort: split
from eventclock15 import rounds
from objectives15 import DemoParser, sources

KIT = "CCSPlayerPawn.CCSPlayer_ItemServices.m_bHasDefuser"


def extract(path, rows, h):
    demo = DemoParser(str(path))
    starts = np.array([s for s, _ in rounds(demo)])
    now = starts[rows["round"].to_numpy() - 1] + 64 * rows.seconds.to_numpy()
    history = now[:, None] - 32 * np.arange(16, -1, -1)
    ticks = np.unique(np.r_[starts, history.ravel()])
    roster = demo.parse_ticks(["team_num", "health", KIT], ticks=ticks.tolist())
    roster = roster[roster.team_num.isin([2, 3])].set_index(["tick", "steamid"])
    kits = np.zeros(h.shape[:3], np.uint8)
    for k, ix in rows.groupby("round").indices.items():
        first = roster.loc[starts[k - 1]]
        order = [sorted(first.index[(first.team_num == side) & (first.health > 0)]) for side in (2, 3)]
        assert list(map(len, order)) == [5, 5]
        times, back = np.unique(history[ix].ravel(), return_inverse=True)
        state = roster.reindex(pd.MultiIndex.from_product([times, order[0] + order[1]]))
        select = back.reshape(len(ix), 17)
        hp = state.health.to_numpy().reshape(-1, 10)[select]
        np.testing.assert_array_equal(hp, h[ix, :, :, 5])
        live = state.health > 0
        assert state.loc[live, KIT].isin([True, False]).all()
        flags = state[KIT].where(live, False).to_numpy(dtype=np.uint8).reshape(-1, 10)
        kits[ix] = flags[select]
        seq = ix[np.argsort(now[ix])]
        linked = np.diff(now[seq]) == 320
        np.testing.assert_array_equal(kits[seq[:-1][linked], -7:], kits[seq[1:][linked], :7])
    assert not kits[:, :, :5].any() and not kits[h[..., 5] <= 0].any()
    return kits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true", help="Check the first development replay without saving")
    test = parser.parse_args().test
    d, h, _, _ = development()
    names = d.series.astype(str) + "/" + d.demo
    kits = np.zeros(h.shape[:3], np.uint8)
    done = set()
    for path, name in sources():
        if test and name != names.iloc[0]:
            continue
        ix = np.flatnonzero(names == name)
        if not len(ix):
            continue
        assert name not in done
        kits[ix] = extract(path, d.iloc[ix], h[ix])
        done.add(name)
        print(len(done), names.nunique(), len(ix), "current CT kits", kits[ix, -1].sum(), flush=True)
        if test:
            assert kits[ix].any()
            return
    assert done == set(names) and kits.any()
    np.save(OUT / "kits-local.npy", kits)


if __name__ == "__main__":
    main()
