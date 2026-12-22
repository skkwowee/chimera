"""Cobaltite. Direct inventory reads at and after the gun kill.

Freeze-end side rosters and HP must agree with Diaspore. Inspect
inventory at the kill, halfway to the pause and the pause. No future
inventory enters. Use development demos only and repeat to verify.
"""

import numpy as np
import pandas as pd
from dahliavalue16 import ZONE
from lazulitescore16 import OUT, setup
from zoisitekit16 import DemoParser, sources

FILE = OUT / "cobaltiteroster-kit-local.npz"


def build():
    z, b, u, fr, _ = setup()
    t = z["tick"][u]
    row = np.arange(len(u))
    pose = z["pos"][u][row[:, None, None], np.arange(3)[None, :, None], z["order"][u, None, :]]
    groups = fr.groupby(fr.series.astype(str) + "/" + fr.demo).indices
    paths = {k: p for p, k in sources() if k in groups}
    result = np.zeros((len(u), 3, 10, 4), bool)
    for m, (key, ix) in enumerate(groups.items(), 1):
        with np.load(OUT / "smokecenters_local" / (key.replace("/", "_") + ".npz")) as f:
            start = f["rounds"][fr["round"].to_numpy()[ix] - 1, 0]
        ticks = t[ix, None] + np.array([-32, -16, 0])
        tab = DemoParser(str(paths[key])).parse_ticks(
            ["team_num", "health", "inventory", "active_weapon_name", ZONE, "has_defuser"],
            ticks=np.unique(np.r_[start, ticks.ravel()]).tolist(),
        )
        tab = tab[tab.team_num.isin([2, 3])].set_index(["tick", "steamid"])
        tab["carry"] = tab.inventory.apply(lambda a: isinstance(a, list) and "C4 Explosive" in a)
        tab["drawn"] = tab.active_weapon_name.fillna("").str.lower().isin(["c4 explosive", "c4"])
        for s in np.unique(start):
            frame = tab.loc[s]
            team = [a for side in [2, 3] for a in sorted(frame.index[(frame.team_num == side) & (frame.health > 0)])]
            assert len(team) == 10
            sel = start == s
            g = tab.reindex(pd.MultiIndex.from_product([ticks[sel].ravel(), team]))
            hp = g.health.to_numpy(float, na_value=0).reshape(-1, 3, 10)
            np.testing.assert_array_equal(hp, pose[ix[sel], :, :, 5])
            result[ix[sel]] = (
                g[["carry", "drawn", ZONE, "has_defuser"]].to_numpy(bool, na_value=False).reshape(-1, 3, 10, 4)
            )
        if m % 5 == 1:
            print(m, len(ix), flush=True)
    result &= pose[..., 5, None] > 0
    # Sugilite masks the kill inventory by who is alive at the pause.
    np.testing.assert_array_equal(result[:, 0] & b["live"][..., None], z["items"][u][row[:, None], z["order"][u]])
    assert not result[:, :, 5:, 0].any() and result[..., 0].sum(2).max() == 1
    print(result.sum((0, 2)), (result[:, 0, :, 0] != result[:, 2, :, 0]).any(1).sum())
    return dict(u=u, kit=result)


if __name__ == "__main__":
    data = build()
    if FILE.exists():
        with np.load(FILE) as f:
            for k, v in data.items():
                np.testing.assert_array_equal(f[k], v)
    else:
        np.savez_compressed(FILE, **data)
