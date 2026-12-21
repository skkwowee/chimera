"""Current inventory, readiness and two map-only routes at each fresh injury.

Use all ten slots. Verify health against the independently extracted
grid. No future objective holders, destinations or plant events.
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from history16 import OUT, development
from inventory16 import ITEMS, DemoParser, sources
from radargrid16 import graph, routes, sites
from ripplegrid16 import read


def sample(path, z, use):
    demo = DemoParser(str(path))
    s, t = z["start"][use], z["tick"][use]
    f = demo.parse_ticks(
        ["team_num", "inventory", "health", "active_weapon_name", "has_defuser", "has_helmet"],
        ticks=np.unique(np.r_[s, t]).tolist(),
    )
    f = f[f.team_num.isin([2, 3])].set_index(["tick", "steamid"])
    ids = {}
    for start in np.unique(s):
        a = f.loc[start]
        teams = [sorted(a.index[(a.team_num == side) & (a.health > 0)]) for side in [2, 3]]
        assert list(map(len, teams)) == [5, 5]
        ids[start] = teams[0] + teams[1]
    players = np.array([ids[k] for k in s], np.uint64)
    h = f.reindex(pd.MultiIndex.from_arrays([np.repeat(t, 10), players.ravel()]))
    hp = h.health.fillna(0).to_numpy()
    np.testing.assert_array_equal(hp.reshape(-1, 10), z["now"][use, :, 5])
    bag = np.array([[v.count(k) for k in ITEMS] if isinstance(v, list) else [0] * len(ITEMS) for v in h.inventory])
    guns = h.active_weapon_name.fillna("").str.lower()
    code = np.select(
        [
            guns == "",
            guns.str.contains("knife|bayonet|karambit|daggers|kukri|navaja|talon|stiletto"),
            guns.str.contains("grenade|flashbang|molotov|incendiary|decoy"),
            guns.str.contains("explosive|c4"),
            guns.str.contains("awp|ssg 08|scar-20|g3sg1"),
            guns.str.contains("ak-47|m4a1|m4a4|famas|galil|aug|sg 553"),
        ],
        np.arange(6),
        6,
    )
    record = np.column_stack([bag[:, :10], h.has_defuser.eq(True), h.has_helmet.eq(True), code]).astype("i2")
    return (record * (hp > 0)[:, None]).reshape(-1, 10, 13)


def travel(d, z):
    root = Path.home() / ".awpy"
    hashes = json.loads((Path(__file__).resolve().parents[1] / "chimera13/geometry.json").read_text())
    meta = (root / "maps/map-data.json").read_bytes()
    assert pd.read_csv(OUT / "gapradar.csv").map_metadata_sha256.eq(hashlib.sha256(meta).hexdigest()).all()
    dist = np.zeros((len(z["r"]), 2, 10, 2), "f")
    nav = np.zeros(dist.shape[:-1], bool)
    x = z["now"]
    live = x[:, :, 5] > 0
    for name, ix in d.iloc[z["r"]].groupby("map").indices.items():
        path = root / "navs" / f"de_{name}.json"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == hashes[name]["sha256"]
        tree, adj = graph(path)
        for k, ids in enumerate(sites(name, tree.data, json.loads(meta)["de_" + name])):
            val, ok = routes(tree, adj, ids, x[ix, :, :3])
            dist[ix, k] = val * live[ix, :, None]
            nav[ix, k] = ok & live[ix]
    np.testing.assert_array_equal(live, (dist > 0).all((1, 3)))
    return dist, nav


def main():
    d = development()[0]
    z = read()
    r = z["r"]
    frame = d.iloc[r]
    key = frame.series.astype(str) + "/" + frame.demo
    groups = frame.groupby(key.to_numpy()).indices
    paths = {name: p for p, name in sources() if name in groups}
    assert len(paths) == len(groups) == 83
    folder = OUT / "ripplekit_local"
    folder.mkdir(exist_ok=True)
    part = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[1] == "--part" else None
    kit = np.zeros((len(r), 10, 13), "i2")
    for k, (name, ix) in enumerate(groups.items()):
        if part is not None and k % 2 != part:
            continue
        cache = folder / (name.replace("/", "_") + ".npz")
        if not cache.exists():
            v = sample(paths[name], z, ix)
            tmp = cache.with_suffix(".tmp.npz")
            np.savez(tmp, ix=ix, tick=z["tick"][ix], kit=v)
            tmp.replace(cache)
            print(k, name, len(ix), flush=True)
        with np.load(cache) as f:
            np.testing.assert_array_equal(f["ix"], ix)
            np.testing.assert_array_equal(f["tick"], z["tick"][ix])
            kit[ix] = f["kit"]
    if part is not None:
        return
    carrier = kit[:, :, 0] > 0
    assert carrier.sum(1).max() == 1 and not carrier[:, 5:].any()
    dist, nav = travel(d, z)
    np.savez(OUT / "ripplekit-local.npz", kit=kit, dist=dist, nav=nav, r=r, tick=z["tick"])
    a = np.arange(len(r))
    c = carrier[a, z["j"]]
    b = carrier[a, z["i"]]
    rows = []
    for name, ix in frame.groupby("map").indices.items():
        rows.append(
            dict(
                map=name,
                n=len(ix),
                held=carrier[ix].sum(),
                victim=c[ix].sum(),
                shooter=b[ix].sum(),
                nav=nav[ix].sum(),
                live=(z["now"][ix, :, 5] > 0).sum(),
                kit=kit[ix, :, 10].sum(),
            )
        )
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(OUT / "ripplekit.csv", index=False)


if __name__ == "__main__":
    main()
