"""Exact AWP discharges in the same four bins as fireclock, including later deaths."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from fireclock16 import OUT, DemoParser, aggregate, development, sources
from history16 import load_forecasts


def parse(job):
    path, key, rows = job
    bounds = np.load(OUT / "smokecenters_local" / (key + ".npz"))["rounds"]
    demo = DemoParser(str(path))
    ev = demo.parse_event("weapon_fire")
    ev = ev[ev.weapon.str.removeprefix("weapon_").eq("awp")]
    roster = demo.parse_ticks(["team_num", "health"], ticks=bounds[:, 0].tolist())
    roster = roster[(roster.health > 0) & roster.team_num.isin([2, 3])]
    c = np.zeros((len(rows), 4, 10), np.int16)
    a = np.full((len(rows), 10), -1, np.int16)
    for k, ix in rows.groupby("round").indices.items():
        start, end = bounds[k - 1]
        at = roster[roster.tick == start]
        ids = pd.Index([str(uid) for side in (2, 3) for uid in sorted(at[at.team_num == side].steamid)])
        assert len(ids) == 10 and ids.is_unique
        z = ev[(ev.tick >= start) & (ev.tick <= end)]
        if z.empty:
            continue
        slots = ids.get_indexer(z.user_steamid.astype(str))
        assert (slots >= 0).all()
        c[ix], a[ix] = aggregate(start + 64 * rows.seconds.to_numpy()[ix], z.tick.to_numpy(int), slots)
    return rows.index.to_numpy(), c, a


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    names = d.series.astype(str) + "/" + d.demo
    groups = d.groupby(names).indices
    jobs = [(path, name.replace("/", "_"), d.iloc[groups[name]]) for path, name in sources() if name in groups]
    all_fire = np.load(OUT / "fireclock-local.npz")["counts"]
    counts = np.full_like(all_fire, -1)
    age = np.full((len(d), 10), -1, np.int16)
    with ProcessPoolExecutor(max_workers=3) as pool:
        for ix, c, a in pool.map(parse, jobs):
            counts[ix] = c
            age[ix] = a
    assert ((counts >= 0) & (counts <= all_fire)).all()
    np.testing.assert_array_equal(age >= 0, counts.any(1))
    np.savez(OUT / "awpclock-local.npz", counts=counts, age=age)
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[:, -1, :, 6] > 0
    rows = []
    for name, use in [("scored", slice(0, n)), ("extra", slice(n, None))]:
        exact = counts[use].any(1)
        carrier = all_fire[use].any(1) & inv[use]
        rows.append(
            dict(
                group=name,
                shooters=exact.sum(),
                carrier_proxy=carrier.sum(),
                both=(exact & carrier).sum(),
                dead=(exact & (h[use, -1, :, 5] <= 0)).sum(),
                windows=exact.any(1).sum(),
            )
        )
    pd.DataFrame(rows).to_csv(OUT / "awpclock.csv", index=False)


if __name__ == "__main__":
    main()
