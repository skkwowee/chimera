"""Local ten-player snapshots around all development preplant gun deaths.
Only offsets at or before a landmark may enter that forecast."""

import numpy as np
import pandas as pd
from crocoiteonairraw16 import OUT, jobs
from crocoiteonairraw16 import ROOT as OLD
from gaplivecache16 import FIELDS, DemoParser

ROOT = OLD.parent / "crocoitefeed"
OFF = np.array([-32, -16, -8, -1, 0, 8, 16, 24, 32])


def tasks():
    from history16 import DEST, development

    d = development()[0]
    parts = d.groupby(d.series.astype(str) + "/" + d.demo).indices
    with np.load(OUT / "popfire-local.npz") as f:
        r, t, p, w, gun, kind, _ = f["events"].T
    ok = (kind == 1) & (gun == 1) & (p >= 0) & (w >= 0) & (w // 5 != p // 5)
    for (name, ix), (path, file, _) in zip(parts.items(), jobs(), strict=True):
        key = name.replace("/", "_")
        assert file.stem == key
        bounds = np.load(OUT / "smokecenters_local" / (key + ".npz"))["rounds"]
        plants = np.load(DEST / "clock_local" / (key + ".npy"))[:, 0]
        u = np.flatnonzero(ok & np.isin(r, ix))
        rnd = d.iloc[r[u]]["round"].to_numpy() - 1
        start, end = bounds[rnd].T
        plant = start + np.where(np.isfinite(plants[rnd]), plants[rnd], 1e7)
        sel = (t[u] >= start + 64) & (t[u] < plant) & (t[u] <= end)
        j = u[sel]
        yield (
            path,
            ROOT / file.name,
            dict(
                r=r[j],
                t=t[j],
                p=p[j],
                w=w[j],
                start=start[sel],
                remaining=end[sel] - t[j],
                plant=plant[sel].astype(int),
            ),
        )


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
    for _, file, a in tasks():
        with np.load(file) as f:
            for k in a:
                np.testing.assert_array_equal(f[k], a[k])
            data.append(dict(f))
    return dict({k: np.concatenate([a[k] for a in data]) for k in data[0]}, off=OFF)


def main():
    ROOT.mkdir(exist_ok=True)
    for n, (path, file, a) in enumerate(tasks()):
        if file.exists():
            continue
        x = extract(path, a)
        tmp = file.with_suffix(".tmp.npz")
        np.savez(tmp, x=x, **a)
        tmp.replace(file)
        print(n, len(x), flush=True)


if __name__ == "__main__":
    main()
