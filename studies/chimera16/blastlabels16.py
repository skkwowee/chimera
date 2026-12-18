"""Opposing HE outcomes only, never model inputs. Per attacker-victim pair:
total dmg_health, HE kill, first HP loss lag (1..128 ticks, 0 absent).
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from fireclock16 import OUT, DemoParser, development, sources
from history16 import load_forecasts


def parse(args):
    path, key, rows = args
    bounds = np.load(OUT / "smokecenters_local" / (key + ".npz"))["rounds"]
    parser = DemoParser(str(path))
    events = dict(parser.parse_events(["player_hurt", "player_death"]))
    frames = []
    for label, table in events.items():
        table = table[table.weapon.str.removeprefix("weapon_") == "hegrenade"].copy()
        table["kill"] = int(label == "player_death")
        if label == "player_death":
            table["dmg_health"] = 0
        else:
            table = table[table.dmg_health > 0]
        frames.append(table[["tick", "user_steamid", "attacker_steamid", "dmg_health", "kill"]])
    he = pd.concat(frames, ignore_index=True)
    roster = parser.parse_ticks(["team_num", "health"], ticks=bounds[:, 0].tolist())
    roster = roster[(roster.health > 0) & roster.team_num.isin([2, 3])]
    result = np.zeros((len(rows), 10, 10, 3), np.int16)
    result[..., 2] = 129
    for k, ix in rows.groupby("round").indices.items():
        start, end = bounds[k - 1]
        first = roster[roster.tick == start]
        ids = [str(uid) for side in (2, 3) for uid in sorted(first[first.team_num == side].steamid)]
        assert len(ids) == 10
        ev = he[(he.tick > start) & (he.tick <= end)]
        attacker = pd.Index(ids).get_indexer(ev.attacker_steamid.astype(str))
        victim = pd.Index(ids).get_indexer(ev.user_steamid.astype(str))
        valid = (attacker >= 0) & (victim >= 0) & (attacker // 5 != victim // 5)
        now = start + 64 * rows.seconds.to_numpy()[ix]
        lag = ev.tick.to_numpy()[None] - now[:, None]
        r, e = np.where(valid[None] & (lag > 0) & (lag <= 128))
        idx = (ix[r], attacker[e], victim[e])
        np.add.at(result[..., 0], idx, ev.dmg_health.to_numpy()[e])
        kill = ev.kill.to_numpy()[e]
        np.maximum.at(result[..., 1], idx, kill)
        np.minimum.at(result[..., 2], idx, np.where(kill, 129, lag[r, e]))
    result[..., 2][result[..., 2] == 129] = 0
    return rows.index.to_numpy(), result


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    names = d.series.astype(str) + "/" + d.demo
    groups = d.groupby(names).indices
    jobs = [(path, name.replace("/", "_"), d.iloc[groups[name]]) for path, name in sources() if name in groups]
    result = np.full((len(d), 10, 10, 3), -1, np.int16)
    expected = np.load(OUT / "hurttype-local.npy", mmap_mode="r")[..., 1]
    expected = np.where(expected <= 128, expected, 0)
    with ProcessPoolExecutor(max_workers=3) as pool:
        for k, (ix, z) in enumerate(pool.map(parse, jobs), 1):
            assert (result[ix] == -1).all()
            np.testing.assert_array_equal(z[..., 2], expected[ix])
            result[ix] = z
            if k % 10 == 0:
                print(k, len(jobs), flush=True)
    assert result.min() == 0
    dmg, kill, lag = result.transpose(3, 0, 1, 2)
    np.testing.assert_array_equal(dmg > 0, lag > 0)
    assert (kill <= (dmg > 0)).all()
    outcomes = np.load(OUT / "outcomes-local.npz")
    i, a, v = np.where(kill)
    np.testing.assert_array_equal(outcomes["who"][i, v], a)
    assert (outcomes["when"][i, v] <= 128).all()
    summaries = []
    for name, x in [("scored", slice(0, n)), ("extra", slice(n, None))]:
        hit = dmg[x] > 0
        summaries.append(
            dict(
                group=name,
                demos=names.iloc[x].nunique(),
                windows=hit.any((1, 2)).sum(),
                pairs=hit.sum(),
                hp=dmg[x].sum(),
                kills=kill[x].sum(),
                multiple_victims=(hit.sum(2) > 1).sum(),
                dead_cut=(hit & (h[x, -1, :, 5, None] <= 0)).sum(),
                lag_mismatch=(lag[x] != expected[x]).sum(),
            )
        )
    table = pd.DataFrame(summaries)
    table.to_csv(OUT / "blastlabels.csv", index=False)
    np.save(OUT / "blastlabels-local.npy", result)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
