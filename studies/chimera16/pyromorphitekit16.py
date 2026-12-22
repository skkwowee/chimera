"""Pyromorphite. Recover C4 possession and defuse kits at each miss.
Use Adamite's round roster and check health at matching poses.
Only count C4 held by living attackers. Missing includes dropped C4.
"""

import time

import numpy as np
import pandas as pd
from jadeitevalue16 import DemoParser, sources
from johannsenitenet16 import ROOT, development, e, m

FILE = ROOT / "pyromorphitekit-items-local.npz"


def weapons(s, z):
    keys = (s.series.astype(str) + "/" + s.demo).to_numpy()
    groups = pd.Series(keys).groupby(keys).indices
    lookup = {k: p for p, k in sources() if k in groups}
    assert len(lookup) == len(groups) <= 83
    n = len(s)
    stats = np.zeros((n, 10, 3), "f")
    begin = time.monotonic()
    for count, (name, ix) in enumerate(groups.items(), 1):
        t = z["tick"][ix]
        start = z["start"][ix]
        parser = DemoParser(str(lookup[name]))
        tab = parser.parse_ticks(
            ["team_num", "inventory", "health", "has_defuser"], ticks=np.unique(np.r_[start, t]).tolist()
        )
        tab = tab[tab.team_num.isin([2, 3])].set_index(["tick", "steamid"])
        for a in np.unique(start):
            at = tab.loc[a]
            order = [j for team in (2, 3) for j in sorted(at.index[(at.team_num == team) & (at.health > 0)])]
            assert len(order) == 10
            idx = ix[start == a]
            q = np.repeat(z["tick"][idx], 10)
            select = pd.MultiIndex.from_arrays([q, np.tile(order, len(idx))])
            block = tab.reindex(select)
            stats[idx, :, 0] = block.health.fillna(0).to_numpy().reshape(-1, 10)
            stats[idx, :, 1] = (
                block.inventory.apply(lambda a: isinstance(a, list) and "C4 Explosive" in a).to_numpy().reshape(-1, 10)
            )
            stats[idx, :, 2] = block.has_defuser.fillna(False).to_numpy().reshape(-1, 10)
        ix = ix[z["age"][ix] == 0]
        np.testing.assert_array_equal(stats[ix, :, 0], z["pos"][ix, :, 5])
        if count % 5 == 1 or count == len(groups):
            print("parsed", count, len(groups), round(time.monotonic() - begin, 2), flush=True)
    return stats


def main():
    r, t, u, x, age, *_ = e.readings()
    s = development()[0].iloc[r].reset_index(drop=True)
    starts = np.zeros_like(t)
    for (series, demo), ix in s.groupby(["series", "demo"]).indices.items():
        with np.load(m.OUT / "smokecenters_local" / f"{series}_{demo}.npz") as f:
            starts[ix] = f["rounds"][s["round"].to_numpy()[ix] - 1, 0]
    assert (t - age >= starts).all() and (age >= 0).all()
    z = dict(tick=t, start=starts, pos=x, age=age)
    stats = weapons(s, z)
    live = stats[:, :, 0] > 0
    c4 = live & (stats[:, :, 1] > 0)
    kit = live & (stats[:, :, 2] > 0)
    print("C4", c4.sum(0), "kit", kit.sum(0), "multiple", (c4.sum(1) > 1).sum())
    assert not c4[:, 5:].any() and c4.sum() > 10000 and kit.sum() > 10000
    np.savez(FILE, r=r, t=t, u=u, c4=c4, kit=kit, live=live)


if __name__ == "__main__":
    main()
