"""Estimate site access only at feed using feed-time C4 inventory."""

import json
from pathlib import Path

import numpy as np
from crocoitejasperroute16 import FILE as JASPER
from crocoitepursesite16 import BAG, ROOT, build, objective
from seleniteview16 import graph, routes, sites

FILE = ROOT / "crocoitecoralfeed-sites-local.npz"


def main():
    z, d, a, x, _ = build()
    b, make = objective(z, d, a)
    s = a["s"]
    ix = np.arange(len(s))
    with np.load(BAG) as bag:
        np.testing.assert_array_equal(bag["s"], s)
        drop = bag["drop"]
        held = bag["held"]
    live = a["live"]
    xyz = np.concatenate([z["x"][s, 4, :, :3], drop[:, None, 4:7]], 1)
    root = Path.home() / ".awpy"
    cfg = json.loads((root / "maps/map-data.json").read_text())
    dist = np.empty((len(s), 11, 2, 2))
    valid = np.empty((len(s), 11, 2), bool)
    for name, ids in d.iloc[z["r"][s]].groupby("map").indices.items():
        tree, adj = graph(root / "navs" / f"de_{name}.json")
        regions = list(sites(name, tree.data, cfg["de_" + name]))
        assert len(regions) == 2
        for k, nodes in enumerate(regions):
            dist[ids, :, k], valid[ids, :, k] = routes(tree, adj, nodes, xyz[ids])
    assert np.isfinite(dist).all()
    with np.load(JASPER) as f:
        np.testing.assert_array_equal(f["s"], s[f["ix"]])
        np.testing.assert_allclose(f["dist"][:, :10], dist[f["ix"], :10])
    age = (z["t"][s] - z["start"][s]) / 64
    wait = z["plant"][s] - z["t"][s]
    actual = wait <= z["remaining"][s]
    assert (wait > 0).all()
    win = a["win"][ix]
    y = np.c_[actual & (wait <= 256), actual & (wait <= 512), actual & (wait <= 1024), actual, win].astype("f")
    print(len(s), held[:, :, 0].sum(), b["released"][ix].sum(), valid[:, :10][live].mean(), y.sum(0), flush=True)
    np.savez(
        FILE,
        s=s,
        ix=ix,
        live=live,
        dist=dist,
        valid=valid,
        drop=drop,
        held=held,
        age=age,
        wait=wait,
        y=y,
        state=np.c_[x["both"][ix], make("full")[ix]],
        plain=x["both"][ix],
        path=a["path"][ix],
        t=a["t"][ix],
        c=a["c"][ix],
        margin=a["margin"][ix],
        illegal=a["illegal"][ix],
        first=a["init"][ix],
    )


if __name__ == "__main__":
    main()
