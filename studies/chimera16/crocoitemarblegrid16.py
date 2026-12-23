"""Opening kill movement labels. Forecasts stop at +32, future positions
only measure signed route progress and survival, including after plants."""

import json
from pathlib import Path

import numpy as np
from crocoitecoralchoice16 import ROOT, ROUTE, development, sample
from crocoitefeedraw16 import OUT
from seleniteview16 import graph, routes, sites

FILE = ROOT / "crocoitemarblegrid-local.npz"


def main():
    d = development()[0]
    z = sample()
    with np.load(OUT / "exactgrid-local.npz") as e, np.load(ROUTE) as f:
        t = f["s"]
        lookup = {(r, t, k, v): j for j, (r, t, k, v) in enumerate(zip(e["r"], e["tick"], e["killer"], e["victim"]))}
        ix, j = np.array(
            [(i, lookup[k]) for i, k in enumerate(zip(*(z[key][t] for key in ("r", "t", "p", "w")))) if k in lookup]
        ).T
        s = t[ix]
        x = e["x"][j]
        live = f["live"][ix]
        print(len(ix), np.unique(live.sum(1), return_counts=True), np.sum(e["remaining"][j] < 320))
        assert len(np.unique(z["r"][s])) == len(s)
        np.testing.assert_allclose(x[:, 9], z["x"][s, 8])
        root = Path.home() / ".awpy"
        cfg = json.loads((root / "maps/map-data.json").read_text())
        pos = x[:, [4, 6, 8, 9, 11, 12, 13], :, :3]
        dist = np.zeros((*pos.shape[:-1], 2))
        ok = np.zeros_like(dist, dtype=bool)
        for name, ids in d.iloc[z["r"][s]].groupby("map").indices.items():
            tree, adj = graph(root / "navs" / f"de_{name}.json")
            for site, nodes in enumerate(sites(name, tree.data, cfg["de_" + name])):
                val, ok[ids, :, :, site] = routes(tree, adj, nodes, pos[ids])
                dist[ids, :, :, site] = val[..., 0]
        np.testing.assert_allclose(dist[:, 3], f["dist"][ix, 10:20, :, 0], atol=0.001)
        survivor = (x[..., 5][:, [11, 12, 13]] > 0) & e["present"][j][:, [11, 12, 13]]
        rank = dist[:, 3].argmin(2)
        turn = np.where(rank == 0, 1, -1)
        bias = (dist[..., 0] - dist[..., 1]) / 2
        swing = (bias[:, 4:] - bias[:, 3:4]) * turn[:, None]
        farther = np.take_along_axis(dist[:, 4:], (1 - rank[:, None, :, None]), axis=3)[..., 0]
        gain = dist[:, 3].max(2)[:, None] - farther
        move = survivor & (swing >= 180) & (gain >= 180)
        flip = move & (dist[:, 4:].argmin(3) != rank[:, None])
        print(move.sum((0, 2)), flip.sum((0, 2)), ok.mean(), survivor.sum((0, 2)))
        np.savez(FILE, s=s, ix=ix, live=live, dist=dist[:, :4], move=move, flip=flip, survive=survivor, ok=ok)


if __name__ == "__main__":
    main()
