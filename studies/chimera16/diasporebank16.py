"""Diaspore. Exact active weapons for every preplant development pause.

Read the same ten player slots at the initiating gun kill, +16 ticks
and the pause at +32. Use freeze-end rosters in stable side order.
Verify all living HP and ammunition against the independent source.
No future inventory or shot information enters these features.
Run again to reparse and compare the local development cache.
"""

import numpy as np
import pandas as pd
from lazulitescore16 import OUT, setup
from zoisitekit16 import COLS, DemoParser, sources

FILE = OUT / "diasporebank-kit-local.npz"
FIELDS = COLS + ["is_scoped", "has_helmet"]


def sample(path, start, t):
    ticks = t[:, None] + np.array([-32, -16, 0])
    assert (ticks >= start[:, None]).all()
    tab = DemoParser(str(path)).parse_ticks(
        ["team_num", "active_weapon_name", *FIELDS], ticks=np.unique(np.r_[start, ticks.ravel()]).tolist()
    )
    tab = tab[tab.team_num.isin([2, 3])].set_index(["tick", "steamid"])
    x = np.zeros((len(t), 3, 10, len(FIELDS)), "f")
    name = np.empty((len(t), 3, 10), "U48")
    for s in np.unique(start):
        frame = tab.loc[s]
        roster = [p for side in (2, 3) for p in sorted(frame.index[(frame.team_num == side) & (frame.health > 0)])]
        assert len(roster) == 10
        use = start == s
        sel = tab.reindex(pd.MultiIndex.from_product([ticks[use].ravel(), roster]))
        x[use] = sel[FIELDS].to_numpy(dtype="f", na_value=0).reshape(-1, 3, 10, len(FIELDS))
        name[use] = sel.active_weapon_name.fillna("").str.lower().to_numpy().reshape(-1, 3, 10)
    return x, name


def build():
    z, b, u, fr, _ = setup()
    n = len(u)
    t = z["tick"][u]
    pose = z["pos"][u][np.arange(n)[:, None, None], np.arange(3)[None, :, None], z["order"][u, None, :]]
    np.testing.assert_array_equal(pose[:, 2, :, 5] > 0, b["live"])
    groups = fr.groupby(fr.series.astype(str) + "/" + fr.demo).indices
    paths = {k: p for p, k in sources() if k in groups}
    print("demos", len(groups), len(paths))
    assert len(paths) == len(groups)
    values = np.zeros((n, 3, 10, len(FIELDS)), "f")
    name = np.empty((n, 3, 10), "U48")
    for m, (key, idx) in enumerate(groups.items(), 1):
        with np.load(OUT / "smokecenters_local" / (key.replace("/", "_") + ".npz")) as f:
            start = f["rounds"][fr["round"].to_numpy()[idx] - 1, 0]
        x, gun = sample(paths[key], start, t[idx])
        use = pose[idx, :, :, 5] > 0
        for i, j in ((10, 5), (8, 8)):
            np.testing.assert_array_equal(x[..., i][use], pose[idx, :, :, j][use])
        values[idx] = x
        name[idx] = gun
        if m % 5 == 1:
            print(m, len(idx), flush=True)
    code, names = pd.factorize(name.ravel(), sort=True)
    print(list(names))
    print("live awp", ((name[:, 2] == "awp") & b["live"]).sum())
    return dict(
        u=u,
        tick=t,
        r=z["r"][u],
        x=values,
        code=code.reshape(name.shape).astype("i2"),
        names=np.asarray(names, dtype=str),
    )


if __name__ == "__main__":
    result = build()
    if FILE.exists():
        with np.load(FILE) as prior:
            for k, x in result.items():
                np.testing.assert_array_equal(prior[k], x)
    else:
        np.savez_compressed(FILE, **result)
