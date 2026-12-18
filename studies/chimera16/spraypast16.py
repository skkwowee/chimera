"""Latest enemy HP hit with a firearm in the past 128 ticks, including now.
Per shooter [age + 1, victim slot (0..9), assault rifle, fatal hit].
All zero if absent. On same-tick ties retain final player_hurt in demo order.
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from fireclock16 import GUNS, OUT, DemoParser, development, sources
from history16 import DEST, load_forecasts

RIFLES = {"ak47", "m4a1", "m4a1_silencer", "sg556", "aug", "galilar", "famas"}


def parse(args):
    path, key, rows = args
    bounds = np.load(OUT / "smokecenters_local" / (key + ".npz"))["rounds"]
    parser = DemoParser(str(path))
    events = dict(parser.parse_events(["player_hurt", "player_death"]))
    hit = events["player_hurt"]
    hit = (
        hit[(hit.dmg_health > 0) & hit.weapon.str.removeprefix("weapon_").isin(GUNS)]
        .sort_values("tick", kind="stable")
        .copy()
    )
    death = events["player_death"]
    keys = ["tick", "attacker_steamid", "user_steamid", "weapon"]
    hit["kill"] = pd.MultiIndex.from_frame(hit[keys]).isin(pd.MultiIndex.from_frame(death[keys]))
    hit["rifle"] = hit.weapon.str.removeprefix("weapon_").isin(RIFLES)
    roster = parser.parse_ticks(["team_num", "health"], ticks=bounds[:, 0].tolist())
    roster = roster[(roster.health > 0) & roster.team_num.isin([2, 3])]
    result = np.zeros((len(rows), 10, 4), np.int16)
    tied = np.zeros((len(rows), 10), bool)
    for k, ix in rows.groupby("round").indices.items():
        start, end = bounds[k - 1]
        first = roster[roster.tick == start]
        ids = [str(uid) for side in (2, 3) for uid in sorted(first[first.team_num == side].steamid)]
        assert len(ids) == 10
        ev = hit[(hit.tick >= start) & (hit.tick <= end)]
        attacker = pd.Index(ids).get_indexer(ev.attacker_steamid.astype(str))
        victim = pd.Index(ids).get_indexer(ev.user_steamid.astype(str))
        valid = (attacker >= 0) & (victim >= 0) & (attacker // 5 != victim // 5)
        now = start + 64 * rows.seconds.to_numpy()[ix]
        age = now[:, None] - ev.tick.to_numpy()[None]
        r, e = np.where(valid[None] & (age >= 0) & (age < 128))
        for z, m in zip(r, e, strict=True):
            dest = ix[z], attacker[m]
            delta = age[z, m] + 1
            tied[dest] = result[dest][0] == delta and result[dest][1] != victim[m]
            result[dest] = delta, victim[m], ev.rifle.iat[m], ev.kill.iat[m]
    return rows.index.to_numpy(), result, tied


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    names = d.series.astype(str) + "/" + d.demo
    groups = d.groupby(names).indices
    jobs = [(path, name.replace("/", "_"), d.iloc[groups[name]]) for path, name in sources() if name in groups]
    result = np.full((len(d), 10, 4), -1, np.int16)
    ties = np.zeros(result.shape[:2], bool)
    with ProcessPoolExecutor(max_workers=4) as pool:
        for k, (ix, z, tie) in enumerate(pool.map(parse, jobs), 1):
            assert (result[ix] == -1).all()
            result[ix] = z
            ties[ix] = tie
            if k % 10 == 0:
                print(k, len(jobs), flush=True)
    assert result.min() == 0 and result.max() <= 128
    lag, victim, rifle, kill = result.transpose(2, 0, 1)
    r, i = np.where(lag > 0)
    j = victim[r, i]
    assert (i // 5 != j // 5).all()
    fire = np.load(OUT / "fireclock-local.npz")["age"]
    contact = np.load(DEST / "contact_local.npy", mmap_mode="r")
    summaries = []
    for name, x in [("scored", slice(0, n)), ("extra", slice(n, None))]:
        a, b = np.where(lag[x] > 0)
        c = victim[x][a, b]
        age = lag[x][a, b] - 1
        summaries.append(
            dict(
                group=name,
                demos=names.iloc[x].nunique(),
                windows=(lag[x] > 0).any(1).sum(),
                shooters=len(a),
                rifles=rifle[x].sum(),
                kills=kill[x].sum(),
                rifle_kills=(kill[x] * rifle[x]).sum(),
                live_rifle_kills=(kill[x] * rifle[x] * (h[x, -1, :, 5] > 0)).sum(),
                ties=ties[x].sum(),
                tick0=(age == 0).sum(),
                tick127=(age == 127).sum(),
                missing_fire=((fire[x][a, b] < 0) | (fire[x][a, b] > age)).sum(),
                missing_contact=(contact[x][a, -1 - age // 32, b, c] == 0).sum(),
                victim_alive_after_kill=(kill[x][a, b] * (h[x][a, -1, c, 5] > 0)).sum(),
            )
        )
    table = pd.DataFrame(summaries)
    print(table.to_string(index=False))
    # Some hurt ticks have no contemporaneous weapon_fire. Keep the actual hurt event.
    assert table[["missing_contact", "victim_alive_after_kill"]].to_numpy().sum() == 0
    table.to_csv(OUT / "spraypast.csv", index=False)
    np.save(OUT / "spraypast-local.npy", result)


if __name__ == "__main__":
    main()
