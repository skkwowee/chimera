"""Estimate site access at feed and +32 using feed-time C4 inventory."""

import json
from pathlib import Path

import numpy as np
from crocoitepursesite16 import BAG, ROOT, build, objective
from crocoitezirconnet16 import FILE as ZIRCON
from seleniteview16 import graph, routes, sites

FILE = ROOT / "crocoitejasperroute-sites-local.npz"


def main():
    z, d, a, x, _ = build()
    b, make = objective(z, d, a)
    with np.load(ZIRCON) as f, np.load(BAG) as bag:
        s = f["s"]
        ix = np.searchsorted(a["s"], s)
        np.testing.assert_array_equal(a["s"][ix], s)
        np.testing.assert_array_equal(bag["s"], a["s"])
        np.testing.assert_array_equal(f["path"], a["path"][ix])
        drop = bag["drop"][ix]
        held = bag["held"][ix]
    live = z["x"][s, 8, :, 5] > 0
    np.testing.assert_array_equal(live, a["live"][ix])
    xyz = np.concatenate([z["x"][s, 4, :, :3], z["x"][s, 8, :, :3], drop[:, None, 4:7]], 1)
    root = Path.home() / ".awpy"
    cfg = json.loads((root / "maps/map-data.json").read_text())
    dist = np.empty((len(s), 21, 2, 2))
    valid = np.empty((len(s), 21, 2), bool)
    for name, ids in d.iloc[z["r"][s]].groupby("map").indices.items():
        tree, adj = graph(root / "navs" / f"de_{name}.json")
        regions = list(sites(name, tree.data, cfg["de_" + name]))
        assert len(regions) == 2
        for k, nodes in enumerate(regions):
            dist[ids, :, k], valid[ids, :, k] = routes(tree, adj, nodes, xyz[ids])
    assert np.isfinite(dist).all()
    age = (z["t"][s] + 32 - z["start"][s]) / 64
    wait = z["plant"][s] - z["t"][s] - 32
    actual = wait <= z["remaining"][s] - 32
    assert (wait > 0).all()
    win = a["win"][ix]
    y = np.c_[actual & (wait <= 256), actual & (wait <= 512), actual & (wait <= 1024), actual, win].astype("f")
    print(len(s), held[:, :, 0].sum(), b["released"][ix].sum(), valid[:, 10:20][live].mean(), y.sum(0), flush=True)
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
