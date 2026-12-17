"""Sample held item, clip and reload flags at or before the forecast only."""

import sys

import numpy as np
import pandas as pd
from history16 import OUT, development

# isort: split
from eventclock15 import rounds
from objectives15 import DemoParser, sources


def extract(path, rows, h):
    demo = DemoParser(str(path))
    starts = np.array([s for s, _ in rounds(demo)])
    now = starts[rows["round"].to_numpy() - 1] + 64 * rows.seconds.to_numpy()
    history = now[:, None] - 32 * np.arange(4, -1, -1)
    ticks = np.unique(np.r_[starts, history.ravel()])
    roster = demo.parse_ticks(
        ["team_num", "health", "active_weapon_name", "active_weapon_ammo", "is_in_reload"], ticks=ticks.tolist()
    )
    roster = roster[roster.team_num.isin([2, 3])].set_index(["tick", "steamid"])
    out = np.zeros((len(rows), 5, 10, 3), np.int16)
    for k, ix in rows.groupby("round").indices.items():
        first = roster.loc[starts[k - 1]]
        order = [sorted(first.index[(first.team_num == side) & (first.health > 0)]) for side in (2, 3)]
        assert list(map(len, order)) == [5, 5]
        state = roster.reindex(pd.MultiIndex.from_product([history[ix].ravel(), order[0] + order[1]]))
        hp = state.health.to_numpy().reshape(-1, 5, 10)
        np.testing.assert_array_equal(hp, h[ix, -5:, :, 5])
        names = state.active_weapon_name.fillna("").str.lower()
        if "--test" in sys.argv and k == rows["round"].min():
            print(state.groupby("active_weapon_name").active_weapon_ammo.agg(["min", "max", "count"]))
        item = np.select(
            [
                names == "",
                names.str.contains("knife|bayonet|karambit|daggers|kukri|navaja|talon|stiletto"),
                names.str.contains("grenade|flashbang|molotov|incendiary|decoy"),
                names.str.contains("c4|explosive"),
                names.str.contains("awp|ssg 08|scar-20|g3sg1"),
            ],
            [0, 1, 2, 3, 4],
            5,
        )
        ammo = state.active_weapon_ammo.fillna(-1).to_numpy()
        reload = state.is_in_reload.astype(float).fillna(-1).to_numpy()
        out[ix] = np.column_stack([item, ammo, reload]).reshape(-1, 5, 10, 3) * (hp > 0)[..., None]
    return out


def main():
    d, h, _, _ = development()
    names = d.series.astype(str) + "/" + d.demo
    out = np.zeros((len(d), 5, 10, 3), np.int16)
    done = set()
    for path, name in sources():
        ix = np.flatnonzero(names == name)
        if not len(ix):
            continue
        assert name not in done
        out[ix] = extract(path, d.iloc[ix], h[ix])
        done.add(name)
        print(len(done), names.nunique(), (out[ix, ..., 2] == 1).sum(), flush=True)
        if "--test" in sys.argv:
            print([np.unique(v, return_counts=True) for v in out[ix].transpose(3, 0, 1, 2)])
            return
    assert done == set(names)
    np.save(OUT / "readystate-local.npy", out)


if __name__ == "__main__":
    main()
