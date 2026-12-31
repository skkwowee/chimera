"""Development only. Sample the kill actor's item and reload flags for outcome labels."""

import numpy as np
import pandas as pd
from crocoitefeedraw16 import OFF, ROOT, DemoParser, tasks

CLOCK = np.arange(0, 65, 8)
ITEMS = ROOT.parent / "linkitems"


def extract(path, a):
    start = a["start"]
    ticks = a["t"][:, None] + CLOCK
    valid = a["remaining"][:, None] >= CLOCK
    parser = DemoParser(str(path))
    frame = parser.parse_ticks(
        ["team_num", "health", "active_weapon_name", "active_weapon_ammo", "is_in_reload"],
        ticks=np.unique(np.r_[start, ticks[valid]]).tolist(),
    )
    roster = frame[frame.team_num.isin([2, 3])].set_index(["tick", "steamid"]).sort_index()
    assert roster.index.is_unique
    lookup = {}
    for t in np.unique(start):
        at = roster.loc[t]
        sides = [sorted(at.index[(at.team_num == j) & (at.health > 0)]) for j in (2, 3)]
        assert list(map(len, sides)) == [5, 5]
        lookup[t] = sides[0] + sides[1]
    player = np.asarray([lookup[t][i] for t, i in zip(start, a["p"], strict=True)], np.uint64)
    rows = roster.reindex(pd.MultiIndex.from_arrays([ticks.ravel(), np.repeat(player, len(CLOCK))]))
    item = rows.active_weapon_name.fillna("").to_numpy("U64").reshape(ticks.shape)
    state = rows[["health", "active_weapon_ammo", "is_in_reload"]].fillna(0).to_numpy("f").reshape(*ticks.shape, 3)
    item[~valid] = ""
    state[~valid] = 0
    return item, state


def main():
    ITEMS.mkdir(exist_ok=True)
    for j, (path, file, a) in enumerate(tasks()):
        dest = ITEMS / file.name
        if not dest.exists():
            item, state = extract(path, a)
            with np.load(file) as f:
                expected = f["x"][np.arange(len(item)), :, a["p"]][:, OFF >= 0][:, :, [5, 8, 9]]
                np.testing.assert_array_equal(state[:, :5], expected)
            tmp = dest.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, item=item, state=state, clock=CLOCK, **a)
            tmp.replace(dest)
        if j % 10 == 0:
            print(j, flush=True)


if __name__ == "__main__":
    main()
