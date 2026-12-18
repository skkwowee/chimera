"""Most recent throw and active burn origin per player at the forecast tick."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from fireclock16 import OUT, DemoParser, development, sources
from history16 import load_forecasts


def parse(args):
    path, key, idx, d = args
    rounds = np.load(OUT / "smokecenters_local" / (key + ".npz"))["rounds"]
    parser = DemoParser(str(path))
    ev = dict(parser.parse_events(["weapon_fire", "inferno_startburn", "inferno_expire", "inferno_extinguish"]))
    roster = parser.parse_ticks(["team_num", "health"], ticks=rounds[:, 0].tolist())
    roster = roster[(roster.health > 0) & roster.team_num.isin([2, 3])]
    result = np.zeros((len(d), 10, 6), dtype="f")
    fire = ev["weapon_fire"].copy()
    fire["weapon"] = fire.weapon.str.removeprefix("weapon_")
    fire = fire[fire.weapon.isin(["hegrenade", "molotov", "incgrenade"])]
    burns = ev["inferno_startburn"]
    ends = pd.concat([ev[k] for k in ("inferno_expire", "inferno_extinguish") if k in ev])
    for k, loc in d.groupby("round").indices.items():
        s, e = rounds[k - 1]
        first = roster[roster.tick == s]
        order = [int(i) for team in (2, 3) for i in sorted(first[first.team_num == team].steamid)]
        assert len(order) == 10
        now = s + 64 * d.seconds.to_numpy()[loc]
        for v in fire[(fire.tick >= s) & (fire.tick <= e)].sort_values("tick").itertuples():
            if pd.isna(v.user_steamid) or int(v.user_steamid) not in order:
                continue
            j = order.index(int(v.user_steamid))
            lag = now - v.tick
            ok = (lag >= 0) & (lag < 192)
            result[loc[ok], j, int(v.weapon != "hegrenade")] = lag[ok] + 1
        for v in burns[(burns.tick >= s) & (burns.tick <= e)].sort_values("tick").itertuples():
            if pd.isna(v.user_steamid) or int(v.user_steamid) not in order:
                continue
            j = order.index(int(v.user_steamid))
            lag = now - v.tick
            expiry = ends.tick[(ends.entityid == v.entityid) & (ends.tick >= v.tick) & (ends.tick <= e)].to_numpy()
            expired = (expiry[:, None] <= now).any(0)
            ok = (lag >= 0) & (lag < 512) & ~expired
            result[loc[ok], j, 2] = lag[ok] + 1
            result[loc[ok], j, 3:] = [v.x, v.y, v.z]
    return idx, result


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    names = d.series.astype(str) + "/" + d.demo
    groups = names.groupby(names).indices
    tasks = [
        (path, key.replace("/", "_"), groups[key], d.iloc[groups[key]]) for path, key in sources() if key in groups
    ]
    out = np.full((len(d), 10, 6), np.nan, dtype="f")
    with ProcessPoolExecutor(max_workers=2) as pool:
        for k, (idx, data) in enumerate(pool.map(parse, tasks)):
            assert np.isnan(out[idx]).all()
            out[idx] = data
            if k % 10 == 0:
                print(k, len(tasks), flush=True)
    assert np.isfinite(out).all()
    np.save(OUT / "burnstate-local.npy", out)
    rows = []
    for sample, z in dict(scored=out[:n], extra=out[n:]).items():
        for j, name in enumerate(["he", "fire", "active"]):
            rows.append(
                dict(sample=sample, kind=name, actors=(z[:, :, j] > 0).sum(), windows=(z[:, :, j] > 0).any(1).sum())
            )
    pd.DataFrame(rows).to_csv(OUT / "burnstate.csv", index=False)


if __name__ == "__main__":
    main()
