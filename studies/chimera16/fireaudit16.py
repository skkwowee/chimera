"""Event-level audit of first opposing damage vs first future gunshot, ticks 1..192.

Retain all ties at the first damage tick. One row per directed link before
aggregation. Use player_hurt weapon and exact weapon_fire ticks as independent
evidence, including hits by players already dead at the forecast cutoff.
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from fireclock16 import GUNS, OUT, DemoParser, development, sources
from history16 import load_forecasts


def parse(args):
    path, key, rows = args
    parser = DemoParser(str(path))
    bounds = np.load(OUT / "smokecenters_local" / (key + ".npz"))["rounds"]
    tables = dict(parser.parse_events(["player_hurt", "weapon_fire"]))
    hit = tables["player_hurt"]
    hit = hit[hit.dmg_health > 0]
    shot = tables["weapon_fire"]
    shot = shot[shot.weapon.str.removeprefix("weapon_").isin(GUNS)]
    shots = {}
    for uid, events in shot.groupby("user_steamid"):
        shots[int(uid)] = np.sort(events.tick.to_numpy())
    lookup = {}
    for e in hit.itertuples():
        if pd.isna(e.attacker_steamid) or pd.isna(e.user_steamid):
            continue
        lookup.setdefault((e.tick, int(e.attacker_steamid), int(e.user_steamid)), set()).add(str(e.weapon))
    roster = parser.parse_ticks(["team_num", "health"], ticks=bounds[:, 0].tolist())
    roster = roster[(roster.health > 0) & roster.team_num.isin([2, 3])]
    result = []
    for k, frame in rows.groupby("round"):
        start, end = bounds[k - 1]
        first = roster[roster.tick == start]
        ids = [int(uid) for side in (2, 3) for uid in sorted(first[first.team_num == side].steamid)]
        assert len(ids) == 10
        for e in frame.itertuples():
            now = start + int(e.seconds) * 64
            tick = now + e.lag
            a, b = ids[e.actor], ids[e.target]
            weapons = lookup[tick, a, b]
            gun = shots.get(a, np.array([], int))
            active = gun[(gun > now) & (gun <= min(end, now + 192))]
            assert e.fire == (active[0] - now if len(active) else 0)
            offset = gun[(gun >= start) & (gun <= end)] - tick
            closest = int(offset[abs(offset).argmin()]) if len(offset) else 99999
            result.append((e.Index, "+".join(sorted(weapons)), closest))
    return result


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    labels = np.load(OUT / "outcomes-local.npz")
    fire = np.load(OUT / "nextfire-local.npy")
    damage = labels["damage"]
    when = labels["when"]
    r, i, j = np.where((damage > 0) & (damage <= 192))
    lag = damage[r, i, j]
    f = d.iloc[r][["series", "demo", "round", "seconds"]].reset_index(drop=True)
    f["actor"] = i
    f["target"] = j
    f["lag"] = lag
    f["fire"] = fire[r, i]
    f["sample"] = np.where(r < n, "scored", "extra")
    f["window"] = r
    f["status"] = np.select(
        [h[r, -1, i, 5] <= 0, (when[r, i] > 0) & (when[r, i] < lag), when[r, i] == lag],
        ["dead_cut", "posthumous", "death_tick"],
        default="alive",
    )
    f["order"] = np.select([f.fire == 0, f.fire > lag, f.fire == lag], ["absent", "later", "same"], default="earlier")
    groups = f.groupby(f.series.astype(str) + "/" + f.demo).indices
    tasks = [(path, name.replace("/", "_"), f.iloc[groups[name]]) for path, name in sources() if name in groups]
    records = []
    with ProcessPoolExecutor(max_workers=3) as pool:
        for k, values in enumerate(pool.map(parse, tasks), 1):
            records.extend(values)
            if k % 10 == 0:
                print(k, len(tasks), flush=True)
    src = pd.DataFrame(records, columns=["id", "weapon", "nearest"]).set_index("id")
    np.testing.assert_array_equal(np.sort(src.index), f.index)
    f = f.join(src)
    f["gun"] = f.weapon.isin(GUNS)
    f["tick_bin"] = np.select(
        [lag == 1, lag <= 8, lag <= 32, lag <= 64, lag <= 128],
        ["1", "2-8", "9-32", "33-64", "65-128"],
        default="129-192",
    )
    f["offset"] = np.select(
        [f.nearest == 0, f.nearest == -1, f.nearest == 1, abs(f.nearest) <= 8],
        ["same", "prior_tick", "next_tick", "within8"],
        default="far",
    )
    results = []
    for scope, mask in dict(
        pair=r >= 0,
        actor=lag == f.groupby(["window", "actor"]).lag.transform("min"),
        first=lag == f.groupby("window").lag.transform("min"),
    ).items():
        q = f[mask]
        tab = (
            q.groupby(["sample", "weapon", "gun", "status", "order", "offset", "tick_bin"])
            .agg(
                links=("window", "size"), windows=("window", "nunique"), min_lag=("lag", "min"), max_lag=("lag", "max")
            )
            .reset_index()
        )
        tab["scope"] = scope
        results.append(tab)
        if scope != "pair":
            print(scope, pd.crosstab([q["sample"], q["status"], q["gun"]], q["order"]).to_string())
    result = pd.concat(results, ignore_index=True)
    result.to_csv(OUT / "fireaudit.csv", index=False)
    print(pd.crosstab(f.weapon, f.order).to_string())
    print(pd.crosstab(f[f.gun].order, f[f.gun].offset).to_string())


if __name__ == "__main__":
    main()
