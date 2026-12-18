"""Latest fire_bullets record matching same-tick firearm weapon_fire.
Zero age code absent, otherwise 1 + tick age; nullable flags -1 unknown.
Actual bullet impacts are not available. Shot angles describe firing pose.
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from fireclock16 import GUNS, OUT, DemoParser, development, sources
from history16 import load_forecasts

FIELDS = [
    "origin_x",
    "origin_y",
    "origin_z",
    "angles_x",
    "angles_y",
    "angles_z",
    "inaccuracy",
    "spread",
    "recoil_index",
    "num_bullets_remaining",
    "item_def_index",
    "player_scoped",
    "player_inair",
    "sound_type",
]


def parse(args):
    path, key, rows, group = args
    result = np.zeros((len(rows), 10, 1 + len(FIELDS)), np.float32)
    parser = DemoParser(str(path))
    events = dict(parser.parse_events(["weapon_fire", "fire_bullets"]))
    gun = events["weapon_fire"]
    gun = gun[gun.weapon.str.removeprefix("weapon_").isin(GUNS)]
    bullet = events.get("fire_bullets", pd.DataFrame())
    report = dict(
        group=group, demos=1, fire=len(gun), bullets=len(bullet), covered=int(not bullet.empty), matched=0, valid=0
    )
    if bullet.empty:
        return rows.index.to_numpy(), result, report
    keys = ["tick", "user_steamid"]
    b = bullet.merge(gun[keys].drop_duplicates(), on=keys, how="inner").sort_values("tick", kind="stable")
    report["matched"] = len(b)
    b = b.reindex(columns=keys + FIELDS).dropna(subset=FIELDS[:9])
    report["valid"] = len(b)
    for name in FIELDS:
        b[name] = pd.to_numeric(b[name], errors="coerce").astype(float).fillna(-1)
    bounds = np.load(OUT / "smokecenters_local" / (key + ".npz"))["rounds"]
    roster = parser.parse_ticks(["team_num", "health"], ticks=bounds[:, 0].tolist())
    roster = roster[(roster.health > 0) & roster.team_num.isin([2, 3])]
    for k, ix in rows.groupby("round").indices.items():
        start, end = bounds[k - 1]
        first = roster[roster.tick == start]
        ids = [str(uid) for side in (2, 3) for uid in sorted(first[first.team_num == side].steamid)]
        assert len(ids) == 10
        now = start + 64 * rows.seconds.to_numpy()[ix]
        ev = b[(b.tick >= start) & (b.tick <= end)]
        slot = pd.Index(ids).get_indexer(ev.user_steamid.astype(str))
        age = now[:, None] - ev.tick.to_numpy()[None]
        r, e = np.where((age >= 0) & (age <= 127) & (slot[None] >= 0))
        _, rev = np.unique((10 * r + slot[e])[::-1], return_index=True)
        keep = len(e) - 1 - rev
        r, e = r[keep], e[keep]
        result[ix[r], slot[e], 0] = age[r, e] + 1
        result[ix[r], slot[e], 1:] = ev[FIELDS].to_numpy()[e]
    return rows.index.to_numpy(), result, report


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
    result = np.full((len(d), 10, 1 + len(FIELDS)), np.nan, np.float32)
    reports = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        for k, (ix, z, report) in enumerate(pool.map(parse, jobs), 1):
            result[ix] = z
            reports.append(report)
            if k % 10 == 0:
                print(k, len(jobs), sum(v["valid"] for v in reports), flush=True)
    assert np.isfinite(result).all()
    age = np.load(OUT / "fireclock-local.npz")["age"]
    lag = result[..., 0]
    assert ((lag == 0) | ((age >= 0) & (lag >= age + 1))).all()
    table = pd.DataFrame(reports).groupby("group").sum()
    for group, x in [("scored", slice(0, n)), ("extra", slice(n, None))]:
        seen = lag[x] > 0
        for key, value in dict(
            fire_slots=(age[x] >= 0).sum(),
            bullet_slots=seen.sum(),
            exact=(seen & (age[x] + 1 == lag[x])).sum(),
            older=(seen & (age[x] + 1 < lag[x])).sum(),
            scoped_known=((result[x, :, 12] >= 0) & seen).sum(),
            air_known=((result[x, :, 13] >= 0) & seen).sum(),
        ).items():
            table.loc[group, key] = value
    print(table.to_string())
    np.save(OUT / "bulletpose-local.npy", result)
    table.to_csv(OUT / "bulletpose.csv")


if __name__ == "__main__":
    main()
