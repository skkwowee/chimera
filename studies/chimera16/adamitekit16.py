"""Adamite. Read all ten active weapons at the end of each miss tick.
Check health and ammunition at matching poses. Use original freeze slot order.
"""

import time

import numpy as np
import pandas as pd
from bustamitevalue16 import loadout
from jadeitevalue16 import COLS, DemoParser, sources
from johannsenitenet16 import ROOT, development, e, m
from pectolitekit16 import FILE as PRIOR

FILE = ROOT / "adamitekit-equipped-local.npz"


def weapons(s, z):
    keys = (s.series.astype(str) + "/" + s.demo).to_numpy()
    groups = pd.Series(keys).groupby(keys).indices
    lookup = {k: p for p, k in sources() if k in groups}
    assert len(lookup) == len(groups) <= 83
    n = len(s)
    stats = np.empty((n, 10, len(COLS)), "f")
    items = np.empty((n, 10), "U48")
    begin = time.monotonic()
    for count, (name, ix) in enumerate(groups.items(), 1):
        t = z["tick"][ix]
        start = z["start"][ix]
        parser = DemoParser(str(lookup[name]))
        tab = parser.parse_ticks(["team_num", "active_weapon_name", *COLS], ticks=np.unique(np.r_[start, t]).tolist())
        tab = tab[tab.team_num.isin([2, 3])].set_index(["tick", "steamid"])
        for a in np.unique(start):
            at = tab.loc[a]
            order = [j for team in (2, 3) for j in sorted(at.index[(at.team_num == team) & (at.health > 0)])]
            assert len(order) == 10
            idx = ix[start == a]
            q = np.repeat(z["tick"][idx], 10)
            select = pd.MultiIndex.from_arrays([q, np.tile(order, len(idx))])
            block = tab.reindex(select)
            items[idx] = block.active_weapon_name.fillna("").str.lower().to_numpy().reshape(-1, 10)
            stats[idx] = block[COLS].to_numpy(dtype="f", na_value=np.nan).reshape(-1, 10, len(COLS))
        ix = ix[z["age"][ix] == 0]
        for i, j in ((10, 5), (8, 8)):
            np.testing.assert_array_equal(np.nan_to_num(stats[ix, :, i]), z["pos"][ix, :, j])
        if count % 5 == 1 or count == len(groups):
            print("parsed", count, len(groups), round(time.monotonic() - begin, 2), flush=True)
    return stats, items


def main():
    r, t, u, x, age, *_ = e.readings()
    s = development()[0].iloc[r].reset_index(drop=True)
    starts = np.zeros_like(t)
    for (series, demo), ix in s.groupby(["series", "demo"]).indices.items():
        with np.load(m.OUT / "smokecenters_local" / f"{series}_{demo}.npz") as f:
            starts[ix] = f["rounds"][s["round"].to_numpy()[ix] - 1, 0]
    assert (t - age >= starts).all() and (age >= 0).all()
    z = dict(tick=t, start=starts, pos=x, age=age)
    stats, items = weapons(s, z)
    kit = loadout(z, stats, items).astype("f")
    with np.load(PRIOR) as f:
        same = age == 0
        for k, v in zip(("r", "t", "u"), (r, t, u), strict=True):
            np.testing.assert_array_equal(f[k], v)
        np.testing.assert_array_equal(f["kit"][same], kit[same])
    print("same", same.sum(), "age", np.unique(age, return_counts=True))
    print(kit.shape, kit.mean((0, 1)))
    np.savez(FILE, r=r, t=t, u=u, kit=kit, age=age, stats=stats[:, :, :10])


if __name__ == "__main__":
    main()
