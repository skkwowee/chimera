"""Locate unresolved bomb drops using only events through the forecast tick."""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from objectives15 import DemoParser, sources


def extract(path, key, d):
    bounds = np.load(OUT / "smokecenters_local" / (key + ".npz"))["rounds"]
    ev = dict(
        DemoParser(str(path)).parse_events(
            ["bomb_pickup", "bomb_dropped", "bomb_planted", "player_death"], player=["X", "Y", "Z"]
        )
    )
    rows = []
    for k, group in d.groupby("round"):
        start, end = bounds[k - 1]

        def ticks(kind, start=start, end=end):
            if kind not in ev:
                return np.array([], int)
            a = ev[kind].tick.to_numpy()
            return a[(a >= start) & (a < end)]

        pick = ticks("bomb_pickup")
        plant = ticks("bomb_planted")
        drops = ev["bomb_dropped"]
        deaths = ev["player_death"]
        for i, sec in group.seconds.items():
            now = start + 64 * int(sec)
            prev = drops[(drops.tick >= start) & (drops.tick <= now)]
            if prev.empty or (plant <= now).any():
                continue
            t = prev.tick.max()
            last = prev[prev.tick == t]
            if len(last) != 1 or ((pick >= t) & (pick <= now)).any():
                continue
            e = last.iloc[0]
            died = ((deaths.tick == t) & (deaths.user_steamid == e.user_steamid)).any()
            # This label is stored separately and never used to select a forecast.
            after = pick[pick > now]
            wait = int(after.min() - now) if len(after) else -1
            rows.append(dict(row=i, age=(now - t) / 64, death=died, x=e.user_X, y=e.user_Y, z=e.user_Z, wait=wait))
    return pd.DataFrame(rows)


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    names = d.series.astype(str) + "/" + d.demo
    folder = OUT / "groundclock_local"
    folder.mkdir(exist_ok=True)
    blocks = []
    seen = set()
    for path, name in sources():
        if name not in set(names):
            continue
        key = name.replace("/", "_")
        file = folder / (key + ".pkl")
        if not file.exists():
            extract(path, key, d[names == name]).to_pickle(file)
        block = pd.read_pickle(file)
        if len(block):
            assert block.row.isin(d[names == name].index).all()
            blocks.append(block)
        assert name not in seen
        seen.add(name)
        print(len(seen), flush=True)
    assert seen == set(names)
    tab = pd.concat(blocks, ignore_index=True).sort_values("row")
    assert tab.row.is_unique
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[:, -1, :5, 0]
    missing = (inv.sum(1) == 0) & (h[:, -1, 0, 13] == 0)
    print(
        "missing", missing[:n].sum(), "events", (tab.row < n).sum(), "consistent", missing[tab.row[tab.row < n]].sum()
    )
    tab = tab[missing[tab.row]].dropna()
    np.save(OUT / "groundwait-local.npy", tab.pop("wait").to_numpy())
    tab.to_pickle(OUT / "groundclock-local.pkl")
    print(tab[tab.row < n].groupby("death").age.describe())


if __name__ == "__main__":
    main()
