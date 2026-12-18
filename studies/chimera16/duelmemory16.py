"""Cumulative opponent history across strictly earlier completed rounds of the same demo."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from fireclock16 import GUNS, OUT, DemoParser, development, sources
from history16 import load_forecasts


def parse(job):
    path, key, rows = job
    bounds = np.load(OUT / "smokecenters_local" / (key + ".npz"))["rounds"]
    demo = DemoParser(str(path))
    hurt = demo.parse_event("player_hurt")
    hurt = hurt[(hurt.dmg_health > 0) & hurt.weapon.str.removeprefix("weapon_").isin(GUNS)]
    roster = demo.parse_ticks(["team_num", "health"], ticks=bounds[:, 0].tolist())
    roster = roster[(roster.health > 0) & roster.team_num.isin([2, 3])]
    history = {}
    out = np.zeros((len(rows), 10, 10, 4), dtype="f")
    for k, (start, end) in enumerate(bounds[: rows["round"].max()]):
        if k:
            assert bounds[k - 1, 1] < start
        at = roster[roster.tick == start]
        ids = [str(uid) for side in (2, 3) for uid in sorted(at[at.team_num == side].steamid)]
        assert len(ids) == len(set(ids)) == 10
        ev = hurt[(hurt.tick > start) & (hurt.tick <= end)]
        a = pd.Index(ids).get_indexer(ev.attacker_steamid.astype(str))
        b = pd.Index(ids).get_indexer(ev.user_steamid.astype(str))
        ok = (a >= 0) & (b >= 0) & (a // 5 != b // 5)
        first = np.full((10, 10), np.inf)
        damage = np.zeros((10, 10))
        np.minimum.at(first, (a[ok], b[ok]), ev.tick.to_numpy()[ok])
        np.add.at(damage, (a[ok], b[ok]), ev.dmg_health.to_numpy()[ok])
        dest = np.flatnonzero(rows["round"].to_numpy() == k + 1)
        for i, j in zip(*np.where(np.arange(10)[:, None] // 5 != np.arange(10) // 5), strict=True):
            record = history.setdefault((ids[i], ids[j]), np.zeros(4))
            out[dest, i, j] = record
            record += np.array([1, first[i, j] < first[j, i], min(100, damage[i, j]) / 100, np.isfinite(first[i, j])])
    assert (out[:, :, :, 0] <= rows["round"].to_numpy()[:, None, None] - 1).all()
    return rows.index.to_numpy(), out


def main():
    d, _, _, _ = development()
    n = len(load_forecasts()[0])
    names = d.series.astype(str) + "/" + d.demo
    groups = d.groupby(names).indices
    jobs = [(path, name.replace("/", "_"), d.iloc[groups[name]]) for path, name in sources() if name in groups]
    result = np.full((len(d), 10, 10, 4), np.nan, dtype="f")
    with ProcessPoolExecutor(max_workers=3) as pool:
        for k, (ix, z) in enumerate(pool.map(parse, jobs), 1):
            result[ix] = z
            if k % 10 == 0:
                print(k, flush=True)
    assert np.isfinite(result).all()
    np.testing.assert_array_equal(result[:, :, :, 0], result[:, :, :, 0].transpose(0, 2, 1))
    np.save(OUT / "duelmemory-local.npy", result)
    rows = []
    for label, ix in [("scored", slice(0, n)), ("extra", slice(n, None))]:
        x = result[ix]
        rows.append(
            dict(
                group=label,
                demos=names[ix].nunique(),
                windows=len(x),
                mean_rounds=x[:, :, :, 0].sum() / len(x) / 50,
                mean_pairs=(x[:, :, :, 1] > 0).sum() / len(x),
            )
        )
    pd.DataFrame(rows).to_csv(OUT / "duelmemory.csv", index=False)


if __name__ == "__main__":
    main()
