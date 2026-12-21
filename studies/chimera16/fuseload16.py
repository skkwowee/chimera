"""Postplant money and observed gun types at the seven contested clocks.
Parse future next-round inventories separately as labels only, using the
same CT roster across rounds in fusecarry16. Equal gun type in consecutive
snapshots does not identify the same weapon object. Development only.
"""

import sys

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from inventory16 import ITEMS, DemoParser, sources


def read(path, key, frame, idx, r, tick, later):
    bounds = np.load(OUT / "smokecenters_local" / (key + ".npz"))["rounds"]
    k = frame["round"].to_numpy() - 1
    start, end = bounds[k].T
    gap = np.array([later.get(q, -1) for q in r[idx]])
    future = end + gap
    freeze = bounds[(k + 1).clip(max=len(bounds) - 1), 0]
    assert (future[gap > 0] < freeze[gap > 0]).all()
    sample = np.unique(np.r_[start, tick[idx], future[gap > 0], freeze[gap > 0]])
    demo = DemoParser(str(path))
    raw = demo.parse_ticks(["team_num", "health", "inventory", "balance", "current_equip_value"], ticks=sample.tolist())
    raw = raw[raw.team_num.isin([2, 3])].set_index(["tick", "steamid"])
    order = {}
    for s in np.unique(start):
        a = raw.loc[s]
        ids = [uid for team in (2, 3) for uid in sorted(a.index[(a.team_num == team) & (a.health > 0)])]
        assert len(ids) == 10
        order[s] = ids
    who = np.array([order[s] for s in start])

    def query(times):
        rows = raw.reindex(pd.MultiIndex.from_arrays([times.repeat(10), who.ravel()]))
        guns = np.array(
            [[int(item in v) for item in ITEMS[6:10]] if isinstance(v, list) else [0] * 4 for v in rows.inventory]
        )
        q = np.c_[rows[["health", "balance", "current_equip_value"]].fillna(0).to_numpy(), guns].astype("f")
        return q.reshape(-1, 10, 7)

    at = query(tick[idx])
    opening = query(np.where(gap > 0, future, -1))
    buy = query(np.where(gap > 0, freeze, -1))
    return dict(idx=idx, r=r[idx], tick=tick[idx], at=at, opening=opening, buy=buy, known=gap > 0)


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    with np.load(OUT / "fusepulse-local.npz") as z:
        r, tick, x = z["r"], z["tick"], z["x"][:, -1]
    names = d.series.astype(str) + "/" + d.demo
    carry = np.load(OUT / "fusecarry-local.npy").reshape(-1, 5, 7)
    later = dict(zip(carry[:, 0, 0].astype(int), carry[:, 0, 2].astype(int), strict=True))
    folder = OUT / "fuseload_local"
    folder.mkdir(exist_ok=True)
    groups = names.iloc[r].groupby(names.iloc[r]).indices
    bank = []
    for path, name in sources():
        if name not in groups:
            continue
        if len(sys.argv) > 1 and sorted(groups).index(name) % 2 != int(sys.argv[1]):
            continue
        ix = groups[name]
        key = name.replace("/", "_")
        file = folder / (key + ".npz")
        if not file.exists():
            val = read(path, key, d.iloc[r[ix]], ix, r, tick, later)
            np.testing.assert_array_equal(val["at"][:, :, 0], x[ix, :, 5])
            tmp = file.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, **val)
            tmp.replace(file)
            print(len(bank) + 1, key, flush=True)
        with np.load(file) as z:
            bank.append(dict(z))
    if len(sys.argv) > 1:
        return
    assert len(bank) == len(groups)
    order = np.argsort(np.concatenate([v["idx"] for v in bank]))
    data = {k: np.concatenate([v[k] for v in bank])[order] for k in bank[0]}
    np.testing.assert_array_equal((r, tick), (data["r"], data["tick"]))
    at, opening, buy, known = [data[k] for k in ("at", "opening", "buy", "known")]
    np.testing.assert_array_equal(at[:, :, 0], x[:, :, 5])
    live = x[:, :, 5] > 0
    np.testing.assert_array_equal(at[:, :, 2][live], x[:, :, 7][live])
    future = carry[np.searchsorted(carry[:, 0, 0], r[known])]
    np.testing.assert_array_equal(future[:, :, 5], opening[known, 5:, 2])
    np.testing.assert_array_equal(future[:, :, 6], buy[known, 5:, 2])
    np.savez_compressed(OUT / "fuseload-local.npz", r=r, tick=tick, at=at)
    np.savez_compressed(OUT / "fuseload-labels-local.npz", r=r, tick=tick, opening=opening, buy=buy, known=known)
    rows = []
    for split, use in (("core", r < n), ("extra", r >= n)):
        for side, a in (("ct", slice(5, 10)), ("t", slice(0, 5))):
            m = use & known & (opening[:, :, 0] > 0).all(1)
            for col, gun in enumerate(ITEMS[6:10], 3):
                flag = (at[m, a, col] > 0) & live[m, a]
                rows.append(
                    dict(
                        split=split,
                        team=side,
                        gun=gun,
                        cuts=m.sum(),
                        held=flag.sum(),
                        same_open=(flag & (opening[m, a, col] > 0)).sum(),
                        same_buy=(flag & (buy[m, a, col] > 0)).sum(),
                        changed=(flag & (opening[m, a, col] == 0) & (opening[m, a, 3:] > 0).any(2)).sum(),
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "fuseload.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
