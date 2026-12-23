"""Ten-player development poses around fresh preplant gunfire. No future selection."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from gaplivecache16 import FIELDS, DemoParser, sources
from history16 import DEST, OUT, development

ROOT = Path(os.environ["BRAUNITE_CACHE"]) / "crocoiteonair"
OFF = np.array([-48, -32, -16, -8, -1, 0, 8, 16, 24, 32, 48, 64])


def jobs():
    d = development()[0]
    parts = d.groupby(d.series.astype(str) + "/" + d.demo).indices
    paths = {name: path for path, name in sources() if name in parts}
    assert len(parts) == len(paths) == 83
    with np.load(OUT / "popfire-local.npz") as f:
        r, t, i, j, gun, kind, hp = f["events"].T
    sel = (kind == 2) & (gun == 1) & (i >= 0)
    events = np.unique(np.c_[r[sel], i[sel], t[sel]], axis=0)
    times = (100 * events[:, 0].astype(np.int64) + events[:, 1]) * 10**7 + events[:, 2]
    events = events[np.r_[True, np.diff(times) > 32]]
    for name, ix in parts.items():
        key = name.replace("/", "_")
        bounds = np.load(OUT / "smokecenters_local" / (key + ".npz"))["rounds"]
        plants = np.load(DEST / "clock_local" / (key + ".npy"))[:, 0]
        r, i, t = events[np.isin(events[:, 0], ix)].T
        rnd = d.iloc[r]["round"].to_numpy() - 1
        start, end = bounds[rnd].T
        plant = start + np.where(np.isfinite(plants[rnd]), plants[rnd], 1e7)
        ok = (t >= start + 64) & (t < plant) & (t <= end)
        order = np.lexsort((i, t, r))
        rows = order[ok[order]]
        a = dict(
            r=r[rows], i=i[rows], t=t[rows], start=start[rows], remaining=(end - t)[rows], plant=plant[rows].astype(int)
        )
        yield paths[name], ROOT / (key + ".npz"), a


def extract(path, a):
    ticks = a["t"][:, None] + OFF
    valid = a["remaining"][:, None] >= OFF
    starts = a["start"]
    parser = DemoParser(str(path))
    roster = parser.parse_ticks(["team_num", *FIELDS], ticks=np.unique(np.r_[starts, ticks[valid]]).tolist())
    roster = roster[roster.team_num.isin([2, 3])].set_index(["tick", "steamid"]).sort_index()
    assert roster.index.is_unique
    lookup = {}
    for start in np.unique(starts):
        at = roster.loc[start]
        order = [sorted(at.index[(at.team_num == side) & (at.health > 0)]) for side in (2, 3)]
        assert list(map(len, order)) == [5, 5]
        lookup[start] = order[0] + order[1]
    ids = np.asarray([lookup[start] for start in starts], np.uint64)
    index = pd.MultiIndex.from_arrays(
        [np.repeat(ticks.ravel(), 10), np.broadcast_to(ids[:, None], (*ticks.shape, 10)).ravel()]
    )
    x = roster.reindex(index)[FIELDS].fillna(0).to_numpy("f").reshape(len(starts), len(OFF), 10, -1)
    x[~valid] = 0
    return x


def read():
    data = []
    for _, file, a in jobs():
        with np.load(file) as f:
            for key in a:
                np.testing.assert_array_equal(f[key], a[key])
            data.append(dict(f))
    return dict({k: np.concatenate([v[k] for v in data]) for k in data[0]}, off=OFF)


def main():
    ROOT.mkdir(exist_ok=True)
    for n, (path, file, a) in enumerate(jobs()):
        if file.exists():
            continue
        x = extract(path, a)
        tmp = file.with_suffix(".tmp.npz")
        np.savez(tmp, x=x, **a)
        tmp.replace(file)
        print(n, len(x), file.name, flush=True)


if __name__ == "__main__":
    main()
