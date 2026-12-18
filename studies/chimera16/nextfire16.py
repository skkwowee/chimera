"""Future first firearm shot labels only. Never input into a forecast."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from fireclock16 import GUNS, OUT, SKIP, DemoParser, aggregate, development, sources
from history16 import load_forecasts


def extract(args):
    path, key, rows, hp, expected, ages = args
    parser = DemoParser(str(path))
    pairs = np.load(OUT / "smokecenters_local" / (key + ".npz"))["rounds"]
    now = pairs[rows["round"].to_numpy() - 1, 0] + 64 * rows.seconds.to_numpy()
    roster = parser.parse_ticks(["team_num", "health"], ticks=np.unique(np.r_[pairs[:, 0], now]).tolist())
    roster = roster[roster.team_num.isin([2, 3])].set_index(["tick", "steamid"])
    shots = parser.parse_event("weapon_fire")
    names = shots.weapon.str.removeprefix("weapon_")
    assert not [v for v in set(names.dropna()) - GUNS - SKIP if not v.startswith("knife")]
    shots = shots[names.isin(GUNS)]
    result = np.full((len(rows), 10), 193, dtype=np.int16)
    for k, ix in rows.groupby("round").indices.items():
        s, e = pairs[k - 1]
        first = roster.loc[s]
        ids = [sorted(first.index[(first.team_num == team) & (first.health > 0)]) for team in (2, 3)]
        assert list(map(len, ids)) == [5, 5]
        order = ids[0] + ids[1]
        health = roster.health.reindex(pd.MultiIndex.from_product([now[ix], order])).to_numpy().reshape(-1, 10)
        np.testing.assert_array_equal(health, hp[ix])
        ev = shots[(shots.tick >= s) & (shots.tick <= e)]
        slots = pd.Index(list(map(str, order))).get_indexer(ev.user_steamid.astype(str))
        assert (slots >= 0).all()
        ticks = ev.tick.to_numpy(dtype=int)
        count, age = aggregate(now[ix], ticks, slots)
        np.testing.assert_array_equal(count, expected[ix])
        np.testing.assert_array_equal(age, ages[ix])
        lag = ticks[None] - now[ix, None]
        row, col = np.where((lag > 0) & (lag <= 192))
        np.minimum.at(result, (ix[row], slots[col]), lag[row, col])
    result[result == 193] = 0
    return rows.index.to_numpy(), result


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    names = d.series.astype(str) + "/" + d.demo
    data = np.load(OUT / "fireclock-local.npz")
    counts, ages = data["counts"], data["age"]
    groups = d.groupby(names).indices
    tasks = [
        (
            path,
            name.replace("/", "_"),
            d.iloc[groups[name]],
            h[groups[name], -1, :, 5],
            counts[groups[name]],
            ages[groups[name]],
        )
        for path, name in sources()
        if name in groups
    ]
    result = np.full((len(d), 10), -1, np.int16)
    with ProcessPoolExecutor(max_workers=3) as pool:
        for k, (ix, labels) in enumerate(pool.map(extract, tasks), 1):
            assert (result[ix] == -1).all()
            result[ix] = labels
            if k % 10 == 0:
                print(k, len(tasks), flush=True)
    assert result.min() == 0 and result.max() <= 192
    assert not result[h[:, -1, :, 5] <= 0].any()
    np.save(OUT / "nextfire-local.npy", result)
    rows = []
    for name, x in [("scored", slice(0, n)), ("extra", slice(n, None))]:
        z = result[x]
        rows.append(
            dict(
                group=name,
                windows=len(z),
                demos=names.iloc[x].nunique(),
                past_verified=counts[x].sum(),
                shooters=(z > 0).sum(),
                active=(z > 0).any(1).sum(),
                tick1=(z == 1).sum(),
                tick192=(z == 192).sum(),
            )
        )
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "nextfire.csv", index=False)
    print(tab.to_string(index=False))


if __name__ == "__main__":
    main()
