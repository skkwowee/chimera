"""Yarrowbay. Four-tick resolution motion targets for development.

Parse 83 development demos only. Absolute start roster order matches
Refugegrid. Zero unavailable and post-round samples. Require exact
agreement at shared times. These frames are for targets and replay
reveal only. They must never be used as forecast features.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development
from refugegrid16 import FIELDS, DemoParser, read, sources
from salalbank16 import FILE

GRID = OUT / "yarrowbaygrid-local.npz"
OFF = np.arange(0, 129, 4)


def main():
    with np.load(FILE) as f:
        t = dict(f)
    d = development()[0]
    z = read()
    keys = (d.series.astype(str) + "/" + d.demo).to_numpy()[t["r"]]
    jobs = {k: p for p, k in sources() if k in set(keys)}
    assert len(jobs) == len(np.unique(keys)) == 83
    r = t["r"]
    ticks = t["clock"][:, None] + OFF
    use = z["remaining"][t["e"], None] >= OFF
    x = np.zeros((len(r), len(OFF), 10, len(FIELDS)), "f")
    ix = np.flatnonzero(np.isin(OFF, z["off"]))
    ref = np.searchsorted(z["off"], OFF[ix])
    for q, k in enumerate(np.unique(keys)):
        ids = np.flatnonzero(keys == k)
        starts = z["start"][t["e"][ids]]
        roster = DemoParser(str(jobs[k])).parse_ticks(
            ["team_num", *FIELDS], ticks=np.unique(np.r_[starts, ticks[ids][use[ids]]]).tolist()
        )
        roster = roster[roster.team_num.isin([2, 3])].set_index(["tick", "steamid"])
        lookup = {}
        for s in np.unique(starts):
            tab = roster.loc[s]
            order = [i for m in (2, 3) for i in sorted(tab.index[(tab.team_num == m) & (tab.health > 0)])]
            assert len(order) == 10
            lookup[s] = order
        players = np.array([lookup[s] for s in starts], np.uint64)
        idx = pd.MultiIndex.from_arrays(
            [np.repeat(ticks[ids].ravel(), 10), np.broadcast_to(players[:, None], (len(ids), len(OFF), 10)).ravel()]
        )
        x[ids] = roster.reindex(idx)[FIELDS].fillna(0).to_numpy("f").reshape(len(ids), len(OFF), 10, -1)
        x[ids] *= use[ids, :, None, None]
        np.testing.assert_array_equal(x[ids[:, None], ix], z["x"][t["e"][ids, None], ref])
        if q % 10 == 0:
            print(q + 1, len(ids), flush=True)
    print(
        "missing live samples",
        (
            (x[..., 5] == 0)
            & use[..., None]
            & (t["dt"][np.arange(len(r))[:, None], t["order"]][:, None, :] > OFF[None, :, None])
        ).sum(),
    )
    fields = dict(r=r, e=t["e"], off=OFF, x=x)
    if GRID.exists():
        with np.load(GRID) as f:
            for k, v in fields.items():
                np.testing.assert_array_equal(f[k], v)
    else:
        np.savez(GRID, **fields)


if __name__ == "__main__":
    main()
