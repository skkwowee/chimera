"""Dahlia. Anonymous replay tracks aligned to every Camellia kill.
Build four local shards with argument ranges 0 1, 1 2, 2 3 and 3 4.
Only samples at or before the chosen forecast tick can enter features.
Later samples are for spectator review or labels. Never cross round end.
"""

import sys

import numpy as np
import pandas as pd
from camelliacue16 import FIELDS, OUT, DemoParser, all_kills, development, read, sources

OFF = np.r_[-32, -16, -8, 0:129:8]


def extract(path, events, frame):
    link = OUT / "smokecenters_local" / (str(frame.series.iloc[0]) + "_" + frame.demo.iloc[0] + ".npz")
    bounds = np.load(link)["rounds"]
    start, end = bounds[frame["round"].to_numpy() - 1].T
    tick = events[:, 1]
    assert ((tick >= start) & (tick <= end)).all()
    times = np.clip(tick[:, None] + OFF, start[:, None], end[:, None])
    rows = DemoParser(str(path)).parse_ticks(
        ["team_num", *FIELDS], ticks=np.unique(np.r_[times.ravel(), start]).tolist()
    )
    rows = rows[rows.team_num.isin([2, 3])].set_index(["tick", "steamid"])
    assert rows.index.is_unique
    roster = {}
    for t in np.unique(start):
        f = rows.loc[t]
        sides = [sorted(f.index[(f.team_num == s) & (f.health > 0)]) for s in (2, 3)]
        assert list(map(len, sides)) == [5, 5]
        roster[t] = sides[0] + sides[1]
    ids = np.array([roster[t] for t in start], np.uint64)
    index = pd.MultiIndex.from_arrays(
        [np.repeat(times.ravel(), 10), np.broadcast_to(ids[:, None], (*times.shape, 10)).ravel()]
    )
    table = rows.reindex(index)
    x = table[FIELDS].fillna(0).to_numpy("f").reshape(len(ids), len(OFF), 10, -1)
    x[tick[:, None] + OFF > end[:, None]] = 0
    return dict(x=x)


def file(k):
    return OUT / f"dahliagrid-{k}-local.npz"


def cache(begin, stop):
    kills = all_kills()
    d = development()[0].iloc[kills[:, 0]].reset_index(drop=True)
    groups = d.groupby(d.series.astype(str) + "/" + d.demo, sort=True).indices
    lookup = {key: path for path, key in sources() if key in groups}
    assert len(groups) == len(lookup)
    for k in range(begin, stop):
        if file(k).exists():
            continue
        records = []
        for key, ix in list(groups.items())[k::4]:
            a = extract(lookup[key], kills[ix], d.iloc[ix])
            records.append(dict(ix=ix, kills=kills[ix], **a))
            print(k, len(records), len(ix), flush=True)
        np.savez_compressed(file(k), **{f: np.concatenate([u[f] for u in records]) for f in records[0]})


def grid(z):
    chunks = []
    for k in range(4):
        with np.load(file(k)) as f:
            np.testing.assert_array_equal(f["kills"], z["kills"][f["ix"]])
            chunks.append((f["ix"], f["x"]))
    ids = np.concatenate([k for k, x in chunks])
    np.testing.assert_array_equal(np.sort(ids), np.arange(len(z["r"])))
    x = np.concatenate([x for k, x in chunks])[ids.argsort()]
    np.testing.assert_array_equal(x[:, [1, 3]], z["x"])
    print("grid", x.shape, flush=True)
    return x


if __name__ == "__main__":
    if len(sys.argv) == 3:
        cache(*map(int, sys.argv[1:]))
    else:
        grid(read())
