"""Reconstruct same-weapon cadence before each cached firearm impact."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from fireclock16 import GUNS, OUT, DemoParser, development, sources
from history16 import load_forecasts


def extract(job):
    path, key, rows, events = job
    demo = DemoParser(str(path))
    bounds = np.load(OUT / "smokecenters_local" / (key + ".npz"))["rounds"]
    f = demo.parse_event("weapon_fire").sort_values("tick")
    f = f[f.weapon.str.removeprefix("weapon_").isin(GUNS)]
    roster = demo.parse_ticks(["team_num", "health"], ticks=bounds[:, 0].tolist())
    roster = roster[(roster.health > 0) & roster.team_num.isin([2, 3])]
    z = np.zeros((len(rows), 10, 5), np.int16)
    for k, ix in rows.groupby("round").indices.items():
        start, end = bounds[k - 1]
        ids = pd.Index(roster[roster.tick == start].sort_values(["team_num", "steamid"]).steamid.astype(str))
        assert len(ids) == 10 and ids.is_unique
        g = f[(f.tick > start) & (f.tick <= end)]
        p = ids.get_indexer(g.user_steamid.astype(str))
        for a, j in zip(*np.where(events[ix, :, 0] > 0), strict=True):
            r = ix[a]
            cutoff = start + int(rows.seconds.iloc[r] * 64)
            t = cutoff - events[r, j, 0]
            assert t + 32 < cutoff
            shots = g[p == j]
            dt = shots.tick.to_numpy(int) - t
            prior = np.flatnonzero((dt >= -32) & (dt <= 0))
            post = np.flatnonzero((dt > 0) & (dt <= 32))
            first = dt[post[0]] if len(post) else 0
            z[r, j, :2] = [first, len(prior)]
            if len(prior) < 2:
                continue
            w = shots.weapon.to_numpy()
            a, b = prior[-2:]
            gap = dt[b] - dt[a]
            if not (w[a] == w[b] and 3 <= gap <= 10):
                continue
            expected = dt[b] + gap
            if expected < 1:
                continue
            strict = len(prior) >= 3 and w[prior[-3]] == w[b] and abs(dt[a] - dt[prior[-3]] - gap) <= 1
            follows = first > 0 and abs(first - expected) <= 1 and w[post[0]] == w[b]
            z[r, j, 2:] = [expected, strict, follows]
    return rows.index.to_numpy(), z


def main():
    d, _, _, _ = development()
    cache = np.load(OUT / "retaliate-local.npz")
    e = cache["event"]
    n = len(load_forecasts()[0])
    groups = d.groupby(d.series.astype(str) + "/" + d.demo).indices
    jobs = [
        (path, name.replace("/", "_"), d.iloc[groups[name]], e[groups[name]])
        for path, name in sources()
        if name in groups
    ]
    z = np.full((len(d), 10, 5), -1, np.int16)
    with ProcessPoolExecutor(max_workers=2) as pool:
        for ix, v in pool.map(extract, jobs):
            z[ix] = v
    assert z.min() >= 0
    r, j = np.where((e[..., 0] > 0) & (e[..., 3] > 0) & (e[..., 5] == 0))
    first, count, due, strict, follows = z[r, j].T
    a = cache["answer"][r, j, j]
    np.testing.assert_array_equal(first, a[:, 0])
    np.testing.assert_array_equal(count == 0, (a[:, 3] == 0) & (a[:, 6] == 0))
    np.save(OUT / "burstpath-local.npy", z)
    rows = []
    for group, scope in [("scored", r < n), ("extra", r >= n)]:
        for name, m in dict(
            all=r >= 0,
            quiet=count == 0,
            due=due > 0,
            strict=strict > 0,
            continued=follows > 0,
            broken=(due > 0) & (follows == 0),
        ).items():
            k = scope & m
            rows.append(
                dict(
                    group=group,
                    case=name,
                    hits=k.sum(),
                    fire=(first[k] > 0).sum(),
                    continued=follows[k].sum(),
                    early=((first[k] > 0) & (first[k] <= 6)).sum(),
                    returned=(a[k, 1] > 0).sum(),
                    first_damage=((a[k, 1] > 0) & (a[k, 1] == first[k])).sum(),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "burstpath.csv", index=False)


if __name__ == "__main__":
    main()
