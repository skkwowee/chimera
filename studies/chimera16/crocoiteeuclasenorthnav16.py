"""Current objective access and replacing a player at intermediate navigation nodes."""

import json
from pathlib import Path

import numpy as np
from crocoitec4path16 import build
from crocoiteeuclaselumenrisk16 import drift, ledger, load, markers
from crocoiteeuclasemeritfactor16 import OUT, lumen
from gapradar16 import sites
from history16 import DEST
from pairpaths16 import graph
from scipy.sparse.csgraph import dijkstra


def store(k):
    return OUT / ("crocoiteeuclasenorth" + k + "-local.npz")


def panel():
    b, z, d, _ = load()
    with np.load(lumen("snap")) as f:
        q = f["q"]
        pose = f["all0_x"]
        prev = f["all32_x"]
        age = f["all0_age"]
        remain = f["all0_remain"]
    with np.load(drift("clock")) as f:
        c = dict(f)
    i, j, x, opt = markers(b, z, c, 192, ledger(b, z))
    row = np.searchsorted(q, i)
    u = b["s"][q]
    live = np.zeros((len(q), 10), bool)
    live[row, j] = True
    state = np.zeros((len(q), 10, 3))
    state[row, j] = x[:, 3:6]
    act = np.zeros((len(q), 10, 8))
    act[row, j] = opt["all"][:, ::3]
    r = z["r"][u]
    tick = z["t"][u] + 224
    assert (z["plant"][u] > tick).all()
    return d, dict(
        q=q,
        r=r,
        t=tick,
        start=z["start"][u],
        live=live,
        state=state,
        act=act,
        age=age,
        remain=remain,
        x=np.stack([prev, prev, pose], 1),
        plant=z["plant"][u] - tick,
    )


def main():
    d, z = panel()
    meta = d.iloc[z["r"]].reset_index(drop=True)
    n = len(meta)
    label = np.full((n, 4), np.nan)
    for (series, demo), ix in meta.groupby(["series", "demo"]).indices.items():
        label[ix] = np.load(DEST / "clock_local" / f"{series}_{demo}.npy")[meta["round"].to_numpy()[ix] - 1]
    has = z["plant"] < 1e6
    np.testing.assert_array_equal(has, np.isfinite(label[:, 0]))
    np.testing.assert_allclose(label[has, 0] + z["start"][has] - z["t"][has], z["plant"][has], atol=1)
    site = np.zeros((n, 2))
    dist = np.zeros((n, 2, 10, 2, 2), np.float32)
    lane = np.zeros((n, 5, 2, 3, 5), np.float32)
    path = Path.home() / ".awpy"
    config = json.loads((path / "maps/map-data.json").read_text())
    for name, ix in meta.groupby("map").indices.items():
        tree, adj = graph(path / "navs" / f"de_{name}.json")
        pos = z["x"][ix, :][:, [0, 2], :, :3]
        err, node = tree.query(pos)
        rows = ix[has[ix]]
        for k, roots in enumerate(sites(name, tree.data, config["de_" + name])):
            region = tree.__class__(tree.data[roots])
            site[rows, k] = region.query(label[rows, 1:])[0]
            route, pred, _ = dijkstra(adj.T, indices=roots, min_only=True, return_predecessors=True)
            line = region.query(pos)[0]
            nav = route[node]
            dist[ix, :, :, k, 0] = np.where((err < 180) & np.isfinite(nav), np.maximum(line, nav), line)
            dist[ix, :, :, k, 1] = line
            src = node[:, 1, :5]
            cur = src.copy()
            ct = node[:, 1, 5:]
            for step, offset in enumerate((150, 350, 600)):
                for _ in range(128):
                    move = (pred[cur] >= 0) & (route[src] < route[cur] + offset)
                    if not move.any():
                        break
                    cur[move] = pred[cur[move]]
                unique, ind = np.unique(cur, return_inverse=True)
                cost = dijkstra(adj.T, indices=unique)
                length = cost[ind.reshape(cur.shape)[:, :, None], ct[:, None, :]]
                direct = np.linalg.norm(tree.data[cur][:, :, None] - pos[:, 1, None, 5:], axis=3)
                lane[ix, :, k, step] = np.where(
                    np.isfinite(length) & (err[:, 1, None, 5:] < 180), np.maximum(direct, length), direct
                )
    z["site"] = np.where(has, 1 + site.argmin(1), 0)
    print(n, has.sum(), np.bincount(z["site"]), (z["plant"] <= 768).sum())
    rays = build(z, d)
    np.savez(store("nav"), **z, **rays, dist=dist, lane=lane)


if __name__ == "__main__":
    main()
