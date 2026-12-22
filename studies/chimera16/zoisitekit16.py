"""Zoisite. Read active gun and attack clocks at each decision in development.

Collect only the round start for slot order and poses at the landmark
and sixteen ticks earlier. Current items and timers never come from a
later decision. Verify all living HP and ammo against independent
through-clock poses. A local cache contains no outcome labels. Running
again re-extracts all demos and checks field equality. Use one Python
process with bounded parser threads. Spectator only.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from estuarygun16 import COLS, DemoParser, sources
from history16 import OUT, development
from rhenitebank16 import load

BANK = Path("/dev/shm/zoisitekit-local.npz")


def read_demo(path, start, clock):
    at = clock[:, None] + np.array([-16, 0])
    assert (at >= start[:, None]).all()
    table = DemoParser(str(path)).parse_ticks(
        ["active_weapon_name", "team_num", *COLS], ticks=np.unique(np.r_[start, at.ravel()]).tolist()
    )
    table = table[table.team_num.isin([2, 3])].set_index(["tick", "steamid"])
    x = np.zeros((len(clock), 2, 10, len(COLS)), "f")
    guns = np.empty((len(clock), 2, 10), "U48")
    for tick in np.unique(start):
        f = table.loc[tick]
        order = [j for team in (2, 3) for j in sorted(f.index[(f.team_num == team) & (f.health > 0)])]
        assert len(order) == 10
        ix = start == tick
        block = table.reindex(pd.MultiIndex.from_product([at[ix].ravel(), order]))
        x[ix] = block[COLS].to_numpy(dtype="f", na_value=np.nan).reshape(-1, 2, 10, len(COLS))
        guns[ix] = block.active_weapon_name.fillna("").str.lower().to_numpy().reshape(-1, 2, 10)
    return x, guns


def main():
    z = load()
    d = development()[0]
    with np.load(OUT / "refugegrid-local.npz") as f:
        ids = pd.MultiIndex.from_arrays([f[k] for k in ("r", "tick", "j")]).get_indexer(
            pd.MultiIndex.from_arrays([z[k] for k in ("r", "tick", "v")])
        )
        assert ids.min() >= 0
        start = f["start"][ids]
    clock = z["tick"] + z["age"]
    groups = d.iloc[z["r"]].groupby((d.series.astype(str) + "/" + d.demo).to_numpy()[z["r"]]).indices
    files = {k: p for p, k in sources() if k in groups}
    assert len(files) == len(groups) == 83
    slots = z["ten_live"]
    x = np.zeros((len(clock), 2, 10, len(COLS)), "f")
    item = np.empty((len(clock), 2, 10), "U48")
    for num, (k, idx) in enumerate(groups.items(), 1):
        x[idx], item[idx] = read_demo(files[k], start[idx], clock[idx])
        live = slots[idx]
        np.testing.assert_array_equal(np.nan_to_num(x[idx, 1, :, 10])[live], z["data"][idx, :, 0][live])
        np.testing.assert_array_equal(np.nan_to_num(x[idx, 1, :, 8])[live], z["data"][idx, :, 3][live])
        print(num, len(idx), flush=True)
    code, names = pd.factorize(item.ravel(), sort=True)
    out = {k: z[k] for k in ("r", "tick", "v", "age")}
    out.update(x=x, code=code.reshape(item.shape).astype("i2"), items=np.asarray(names, dtype=str))
    if BANK.exists():
        with np.load(BANK) as f:
            for k, v in out.items():
                np.testing.assert_array_equal(f[k], v)
    else:
        np.savez(BANK, **out)


if __name__ == "__main__":
    main()
