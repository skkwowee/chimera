"""Development spectator audit. Counts are episodes unless noted.

Impact inventory is up to 16 ticks stale at the forecast. Selected C4
does not establish plant initiation. Lag bands count completed plants
after the update, including potentially ongoing attempts. Never feed
lag, remaining round duration or eventual site into a forecast.
Site indices follow static radar boxes. Count fallback per live
player-site pair. Site assignments here describe the impact holder's
nearest route at update if alive, excluding exact ties.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from crocoitepulsenet16 import at, development, eligible, sample
from radargrid16 import OUT, graph, routes, sites


def inventory(r, tick):
    with np.load(OUT / "aragoniteitem-inventory-local.npz") as f:
        impact = f["age"] == 0
        index = pd.MultiIndex.from_arrays([f["r"][impact], f["tick"][impact]])
        assert index.is_unique
        pos = index.get_indexer(pd.MultiIndex.from_arrays([r, tick]))
        assert (pos >= 0).all()
        return f["kit"][impact][pos]


def main():
    z = sample()
    base = eligible(z)
    lag = z["plant"] - z["t"] - 16
    use = base & (lag > 0)
    r, tick = z["r"][use], z["t"][use]
    a = at(z, 16)[use]
    live = a[:, :, 5] > 0
    kit = inventory(r, tick)
    holder = kit[:, :, 0] > 0
    selected = kit[:, :, 12] == 3
    assert not holder[:, 5:].any() and holder.sum(1).max() <= 1
    assert not (a[:, :, 13] > 0).any()
    assert (z["remaining"][use] >= 16).all()
    assert (z["remaining"][use] - 16 >= lag[use])[np.isfinite(lag[use])].all()
    path = Path.home() / ".awpy"
    config = json.loads((path / "maps/map-data.json").read_text())
    maps = development()[0]["map"].to_numpy()[z["r"]]
    rows = []
    for name in np.unique(maps[base]):
        idx = maps[use] == name
        tree, adj = graph(path / "navs" / f"de_{name}.json")
        roots = sites(name, tree.data, config["de_" + name])
        (d0, ok0), (d1, ok1) = [routes(tree, adj, s, a[idx, :, :3]) for s in roots]
        near = d0[:, :, 0] - d1[:, :, 0]
        held = holder[idx] & live[idx]
        active = selected[idx].any(1)
        delay = lag[use][idx]
        rows.append(
            dict(
                map=name,
                planted_by_update_excluded=(base & (maps == name) & ~use).sum(),
                episodes=len(delay),
                rounds=np.unique(r[idx]).size,
                clocks=len(set(zip(r[idx], tick[idx]))),
                plant16=(delay <= 16).sum(),
                plant200=(delay <= 200).sum(),
                plant512=(delay <= 512).sum(),
                plant768=(delay <= 768).sum(),
                plant_any=np.isfinite(delay).sum(),
                holder_at_hit=holder[idx].any(1).sum(),
                selected_at_hit=active.sum(),
                selected_without_holder=(selected[idx] & ~holder[idx]).any(1).sum(),
                selected_plant200=(active & (delay <= 200)).sum(),
                selected_plant768=(active & (delay <= 768)).sum(),
                holder_live=held.sum(),
                holder_nearer0=(held & (near < 0)).sum(),
                holder_nearer1=(held & (near > 0)).sum(),
                live_site_pairs=2 * live[idx].sum(),
                fallback=(live[idx] & ~ok0).sum() + (live[idx] & ~ok1).sum(),
            )
        )
    df = pd.DataFrame(rows).set_index("map")
    df.loc["all"] = df.sum()
    df.to_csv(OUT / "crocoitemapaudit.csv")
    print(df.to_string())


if __name__ == "__main__":
    main()
