"""Per-player gunfire counts relative to each enemy or friendly step onset."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from fireclock16 import GUNS, OUT, DemoParser, development, sources


def extract(job):
    path, key, rows = job
    demo = DemoParser(str(path))
    bounds = np.load(OUT / "smokecenters_local" / (key + ".npz"))["rounds"]
    onset = np.load(OUT / "pulse_local" / (key + ".npz"))["onset"]
    f = demo.parse_event("weapon_fire")
    f = f[f.weapon.str.removeprefix("weapon_").isin(GUNS)]
    roster = demo.parse_ticks(["team_num", "health"], ticks=bounds[:, 0].tolist())
    roster = roster[(roster.health > 0) & roster.team_num.isin([2, 3])]
    result = np.zeros((len(rows), 10, 10, 9), np.int16)
    for k, ix in rows.groupby("round").indices.items():
        start, end = bounds[k - 1]
        ids = pd.Index(roster[roster.tick == start].sort_values(["team_num", "steamid"]).steamid.astype(str))
        assert len(ids) == 10 and ids.is_unique
        g = f[(f.tick >= start) & (f.tick <= end)]
        slot = ids.get_indexer(g.user_steamid.astype(str))
        assert (slot >= 0).all()
        rr, j = np.where(onset[ix, :, 0] > 0)
        r = ix[rr]
        now = start + 64 * rows.seconds.to_numpy()[r]
        t = now - onset[r, j, 0].astype(int)
        assert (t + 32 < now).all() and (t - 32 >= start).all()
        lag = g.tick.to_numpy()[None] - t[:, None]
        for b, (lo, hi) in enumerate(
            [(-32, -26), (-25, -9), (-8, -4), (-3, -1), (0, 0), (1, 3), (4, 8), (9, 25), (26, 32)]
        ):
            a, z = np.where((lag >= lo) & (lag <= hi))
            np.add.at(result, (r[a], j[a], slot[z], b), 1)
    return rows.index.to_numpy(), result


def main():
    d = development()[0]
    groups = d.groupby(d.series.astype(str) + "/" + d.demo).indices
    jobs = [(path, name.replace("/", "_"), d.iloc[groups[name]]) for path, name in sources() if name in groups]
    z = np.full((len(d), 10, 10, 9), -1, np.int16)
    with ProcessPoolExecutor(max_workers=2) as pool:
        for ix, v in pool.map(extract, jobs):
            z[ix] = v
    assert z.min() >= 0
    np.save(OUT / "pulsefine-local.npy", z)


if __name__ == "__main__":
    main()
