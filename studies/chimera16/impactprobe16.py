"""Check explicit impact coverage against firearm discharges in development.

If impacts exist, cache latest gunshot per player in last 128 ticks:
age+1 (0 missing), approximate eye XYZ, furthest same-tick impact XYZ,
same-tick impact count. Zero count means missing endpoint. No imputation.
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from fireclock16 import GUNS, OUT, DemoParser, development, sources
from history16 import load_forecasts


def parse(args):
    path, key, rows, split = args
    parser = DemoParser(str(path))
    events = dict(parser.parse_events(["weapon_fire", "bullet_impact"], player=["X", "Y", "Z", "duck_amount"]))
    gun = events["weapon_fire"]
    gun = gun[gun.weapon.str.removeprefix("weapon_").isin(GUNS)].sort_values("tick", kind="stable")
    impact = events.get("bullet_impact", pd.DataFrame())
    counts = dict(
        group=split, demos=1, fire=len(gun), impact=len(impact), covered_demos=int(not impact.empty), matched_fire=0
    )
    if impact.empty:
        return rows.index.to_numpy(), None, counts
    bounds = np.load(OUT / "smokecenters_local" / (key + ".npz"))["rounds"]
    roster = parser.parse_ticks(["team_num", "health"], ticks=bounds[:, 0].tolist())
    roster = roster[(roster.health > 0) & roster.team_num.isin([2, 3])]
    ends = {
        (tick, str(uid)): g[["x", "y", "z"]].to_numpy() for (tick, uid), g in impact.groupby(["tick", "user_steamid"])
    }
    counts["matched_fire"] = sum((e.tick, str(e.user_steamid)) in ends for e in gun.itertuples())
    result = np.zeros((len(rows), 10, 8), np.float32)
    for k, ix in rows.groupby("round").indices.items():
        start, end = bounds[k - 1]
        first = roster[roster.tick == start]
        ids = [str(uid) for side in (2, 3) for uid in sorted(first[first.team_num == side].steamid)]
        assert len(ids) == 10
        now = start + 64 * rows.seconds.to_numpy()[ix]
        for e in gun[(gun.tick >= start) & (gun.tick <= end)].itertuples():
            uid = str(e.user_steamid)
            if uid not in ids:
                continue
            slot = ids.index(uid)
            age = now - e.tick
            valid = (age >= 0) & (age < 128)
            if not valid.any():
                continue
            origin = np.array([e.user_X, e.user_Y, e.user_Z + 64 - 18 * e.user_duck_amount])
            points = ends.get((e.tick, uid), [])
            far = points[np.linalg.norm(points - origin, axis=1).argmax()] if len(points) else np.zeros(3)
            result[ix[valid], slot, 0] = age[valid] + 1
            result[ix[valid], slot, 1:] = np.r_[origin, far, len(points)]
    return rows.index.to_numpy(), result, counts


def main():
    d, _, _, _ = development()
    n = len(load_forecasts()[0])
    names = d.series.astype(str) + "/" + d.demo
    groups = d.groupby(names).indices
    jobs = [
        (path, name.replace("/", "_"), d.iloc[groups[name]], "scored" if groups[name][0] < n else "extra")
        for path, name in sources()
        if name in groups
    ]
    assert len(jobs) == len(groups) == 83
    reports = []
    result = np.zeros((len(d), 10, 8), np.float32)
    with ProcessPoolExecutor(max_workers=3) as pool:
        for k, (ix, z, counts) in enumerate(pool.map(parse, jobs), 1):
            reports.append(counts)
            if z is not None:
                result[ix] = z
            if k % 10 == 0:
                print(k, len(jobs), sum(v["impact"] for v in reports), flush=True)
    table = pd.DataFrame(reports).groupby("group").sum()
    table["coverage"] = table.matched_fire / table.fire
    table.to_csv(OUT / "impactprobe.csv")
    print(table.to_string())
    if table.impact.sum() > 0:
        assert np.isfinite(result).all()
        np.save(OUT / "impactprobe-local.npy", result)


if __name__ == "__main__":
    main()
