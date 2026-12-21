"""Reconstruct the first firearm kill and subsequent team response.

Keep rounds from the development table with a unique opposing firearm
kill as the first death. Sample ten players from two seconds before
to five seconds after. The valid window ends with the round. Future
poses are for outcomes or later landmark forecasts only.
"""

import sys

import numpy as np
import pandas as pd
from gaplivecache16 import FIELDS, DemoParser, sources
from history16 import OUT, development, load_forecasts

OFF = np.array([-128, -64, -32, -16, -8, -1, 0, 8, 16, 32, 64, 128, 192, 320])


def first(d):
    with np.load(OUT / "popfire-local.npz") as z:
        log = z["events"]
    dead = log[log[:, 5] == 1]
    records = []
    for _, q in d.groupby(["series", "demo", "round"]).indices.items():
        r = q.min()
        a, b = np.searchsorted(dead[:, 0], [r, r + 1])
        status = 0
        if a == b:
            tick, k, v = -1, -1, -1
            status = 1
        else:
            _, tick, k, v, gun, _, _ = dead[a]
            if a + 1 < b and dead[a + 1, 1] == tick:
                status = 2
            elif not gun or min(k, v) < 0 or k // 5 == v // 5:
                status = 3
        records.append((r, tick, k, v, status))
    return np.array(sorted(records))


def parse(path, name, d, rows):
    r, tick, k, v = rows[:, :4].T
    key = name.replace("/", "_")
    bounds = np.load(OUT / "smokecenters_local" / (key + ".npz"))["rounds"]
    start, end = bounds[d.iloc[r]["round"].to_numpy() - 1].T
    times = tick[:, None] + OFF
    valid = (times >= start[:, None]) & (times <= end[:, None])
    parser = DemoParser(str(path))
    table = parser.parse_ticks(["team_num", *FIELDS], ticks=np.unique(np.r_[start, times[valid]]).tolist())
    table = table[table.team_num.isin([2, 3])].set_index(["tick", "steamid"])
    assert table.index.is_unique
    x = np.zeros((len(r), len(OFF), 10, len(FIELDS)), "f")
    present = np.zeros(x.shape[:-1], bool)
    for i, s in enumerate(start):
        init = table.loc[s]
        ids = [pid for side in (2, 3) for pid in sorted(init.index[(init.team_num == side) & (init.health > 0)])]
        assert len(ids) == 10
        seen = table.reindex(pd.MultiIndex.from_product([times[i], ids]))
        present[i] = valid[i, :, None] & seen.health.notna().to_numpy().reshape(len(OFF), 10)
        x[i] = seen[FIELDS].fillna(0).to_numpy("f").reshape(len(OFF), 10, -1)
    x[~present] = 0
    return dict(
        r=r, tick=tick, clock=(tick - start) / 64, killer=k, victim=v, x=x, present=present, remaining=end - tick
    )


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    rows = first(d)
    take = rows[rows[:, 4] == 0]
    groups = d.iloc[take[:, 0]]
    groups = groups.groupby(groups.series.astype(str) + "/" + groups.demo).indices
    folder = OUT / "exactgrid_local"
    folder.mkdir(exist_ok=True)
    bank = []
    for path, name in sources():
        if name not in groups:
            continue
        if len(sys.argv) > 1 and sorted(groups).index(name) % 2 != int(sys.argv[1]):
            continue
        file = folder / (name.replace("/", "_") + ".npz")
        q = take[groups[name]]
        if not file.exists():
            tmp = file.with_suffix(".pending.npz")
            np.savez_compressed(tmp, **parse(path, name, d, q))
            tmp.replace(file)
            print(len(bank) + 1, name, len(q), flush=True)
        with np.load(file) as z:
            np.testing.assert_array_equal(q[:, :4].T, [z[k] for k in ("r", "tick", "killer", "victim")])
            bank.append(dict(z))
    if len(sys.argv) > 1:
        return
    assert len(bank) == len(groups)
    data = {k: np.concatenate([b[k] for b in bank]) for k in bank[0]}
    order = np.argsort(data["r"])
    data = {k: v[order] for k, v in data.items()}
    r, x, v = data["r"], data["x"], data["victim"]
    np.testing.assert_array_equal(take[:, 0], r)
    valid = (x[:, 5, :, 5] > 0).all(1) & ((x[:, 6, :, 5] > 0) == (np.arange(10) != v[:, None])).all(1)
    out = {k: v[valid] for k, v in data.items()}
    assert np.isfinite(x).all()
    with np.load(OUT / "gaplivecache-local.npz") as z:
        key = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
        lookup = {(key[k], tick): i for i, (k, tick) in enumerate(zip(r, data["tick"], strict=True)) if valid[i]}
        index = np.array([lookup.get((key[k], t), -1) for k, t in zip(z["r"], z["tick"], strict=True)])
        mask = index >= 0
        np.testing.assert_array_equal(x[index[mask], 4:7], z["x"][mask, -3:, :, : len(FIELDS)])
        checked = set(index[mask])
    np.savez_compressed(OUT / "exactgrid-local.npz", offsets=OFF, **out)
    report = []
    for split, which in (("core", False), ("extra", True)):
        m = (r >= n) == which
        a = m & valid
        q = rows[(rows[:, 0] >= n) == which, 4]
        report.append(
            dict(
                split=split,
                rounds=len(q),
                no_death=(q == 1).sum(),
                tied=(q == 2).sum(),
                other=(q == 3).sum(),
                unaligned=(m & ~valid).sum(),
                n=a.sum(),
                verified=np.isin(np.flatnonzero(a), list(checked)).sum(),
                postplant=x[a, 6, :, 13].any(1).sum(),
                short=(data["remaining"][a] < 320).sum(),
                t_kill=(data["killer"][a] < 5).sum(),
            )
        )
    report = pd.DataFrame(report)
    report.to_csv(OUT / "exactgrid.csv", index=False)
    print(report.to_string(index=False))


if __name__ == "__main__":
    main()
