"""Future first HP damage labels for each opposing attacker-victim pair.

Channels gun, HE, inferno including Molotov, other. Lags 1..192 ticks
after cutoff, zero absent. Keep simultaneous types and posthumous damage.
Never join these labels to predictor inputs.
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from fireclock16 import GUNS, OUT, DemoParser, development, sources
from history16 import load_forecasts

TYPES = ["gun", "he", "inferno", "other"]


def parse(args):
    path, key, rows, expected = args
    bounds = np.load(OUT / "smokecenters_local" / (key + ".npz"))["rounds"]
    parser = DemoParser(str(path))
    hurt = parser.parse_event("player_hurt")
    hurt = hurt[hurt.dmg_health > 0].copy()
    weapon = hurt.weapon.str.removeprefix("weapon_")
    hurt["channel"] = np.select(
        [weapon.isin(GUNS), weapon == "hegrenade", weapon.isin(["inferno", "molotov", "incgrenade"])],
        [0, 1, 2],
        default=3,
    )
    roster = parser.parse_ticks(["team_num", "health"], ticks=bounds[:, 0].tolist())
    roster = roster[(roster.health > 0) & roster.team_num.isin([2, 3])]
    result = np.full((len(rows), 10, 10, 4), 193, np.int16)
    for k, ix in rows.groupby("round").indices.items():
        start, end = bounds[k - 1]
        first = roster[roster.tick == start]
        ids = [str(uid) for side in (2, 3) for uid in sorted(first[first.team_num == side].steamid)]
        assert len(ids) == 10
        ev = hurt[(hurt.tick > start) & (hurt.tick <= end)]
        attacker = pd.Index(ids).get_indexer(ev.attacker_steamid.astype(str))
        victim = pd.Index(ids).get_indexer(ev.user_steamid.astype(str))
        valid = (attacker >= 0) & (victim >= 0) & (attacker // 5 != victim // 5)
        now = start + 64 * rows.seconds.to_numpy()[ix]
        lag = ev.tick.to_numpy()[None] - now[:, None]
        r, e = np.where(valid[None] & (lag > 0) & (lag <= 192))
        np.minimum.at(result, (ix[r], attacker[e], victim[e], ev.channel.to_numpy()[e]), lag[r, e])
    np.testing.assert_array_equal(result.min(3), np.where((expected > 0) & (expected <= 192), expected, 193))
    result[result == 193] = 0
    return rows.index.to_numpy(), result


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    data = np.load(OUT / "outcomes-local.npz")
    damage = data["damage"]
    names = d.series.astype(str) + "/" + d.demo
    groups = d.groupby(names).indices
    jobs = [
        (path, name.replace("/", "_"), d.iloc[groups[name]], damage[groups[name]])
        for path, name in sources()
        if name in groups
    ]
    result = np.full((len(d), 10, 10, 4), -1, np.int16)
    with ProcessPoolExecutor(max_workers=3) as pool:
        for k, (ix, z) in enumerate(pool.map(parse, jobs), 1):
            assert (result[ix] == -1).all()
            result[ix] = z
            if k % 10 == 0:
                print(k, len(jobs), flush=True)
    assert result.min() == 0 and result.max() <= 192
    np.testing.assert_array_equal(
        np.where(result > 0, result, 193).min(3), np.where((damage > 0) & (damage <= 192), damage, 193)
    )
    fire = np.load(OUT / "nextfire-local.npy")
    gun = result[..., 0]
    assert not ((gun > 0) & ((fire[:, :, None] == 0) | (fire[:, :, None] > gun))).any()
    when = data["when"]
    summaries = []
    for name, x in [("scored", slice(0, n)), ("extra", slice(n, None))]:
        for c, label in enumerate(TYPES):
            v = result[x, ..., c]
            present = v > 0
            summaries.append(
                dict(
                    group=name,
                    channel=label,
                    windows=present.any((1, 2)).sum(),
                    pairs=present.sum(),
                    first=(present & (v == damage[x])).sum(),
                    dead_cut=(present & (h[x, -1, :, 5, None] <= 0)).sum(),
                    posthumous=(present & (when[x, :, None] > 0) & (v > when[x, :, None])).sum(),
                    tick1=(v == 1).sum(),
                    tick192=(v == 192).sum(),
                )
            )
    table = pd.DataFrame(summaries)
    table.to_csv(OUT / "hurttype.csv", index=False)
    np.save(OUT / "hurttype-local.npy", result)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
