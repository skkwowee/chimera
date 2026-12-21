"""Map-only distances to two approximate site footprints, no plant history.

Bounds in pixels on the public AWPy 1024px radar layers. Use the extents
of the orange site outlines, not a fit to play or plant data. The left
box is first except on Nuke, where upper is first. These are rough boxes,
not exact plant volumes. Filter Overpass's underpass and use distinct
Nuke floor masks. Use the map mesh to get directed travel distance.
Compare replay zone flags and planted positions only as diagnostics.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from history16 import OUT, development
from pairpaths16 import graph
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

BOUNDS = {
    "ancient": [(271, 241, 349, 293), (720, 391, 812, 449)],
    "anubis": [(299, 470, 372, 540), (715, 206, 831, 318)],
    "dust2": [(168, 81, 258, 176), (778, 136, 849, 208)],
    "inferno": [(453, 180, 543, 269), (794, 639, 866, 753)],
    "mirage": [(200, 250, 272, 328), (521, 755, 593, 811)],
    "nuke": [(565, 485, 618, 548), (550, 514, 618, 602)],
    "overpass": [(428, 156, 580, 267), (686, 298, 745, 361)],
    "vertigo": [(193, 203, 261, 280), (666, 574, 777, 624)],
}


def sites(m, points, info):
    x = (points[:, 0] - info["pos_x"]) / info["scale"]
    y = (info["pos_y"] - points[:, 1]) / info["scale"]
    for j, (left, top, right, bottom) in enumerate(BOUNDS[m]):
        sel = (x >= left) & (x <= right) & (y >= top) & (y <= bottom)
        if m == "nuke":
            sel &= (points[:, 2] >= info["lower_level_max_units"]) == (j == 0)
        if m == "vertigo":
            sel &= points[:, 2] >= info["lower_level_max_units"]
        if m == "overpass" and j == 0:
            sel &= points[:, 2] > 400
        assert sel.any()
        yield np.flatnonzero(sel)


def main():
    d, h, _, _ = development()
    with np.load(OUT / "gaplivecache-local.npz") as z:
        r, lag, x = z["r"], z["lags"], z["x"]
    lags = np.asarray([128, 64, 32, 0])
    frames = np.array([np.flatnonzero(lag == k).item() for k in lags])
    live = x[:, -1, :, 5] > 0
    valid = x[..., 5] > 0
    last = np.maximum.accumulate(np.where(valid, np.arange(len(lag))[None, :, None], -1), axis=1)[:, frames]
    assert ((last >= 0) | ~live[:, None]).all()
    pos = x[np.arange(len(x))[:, None, None], last.clip(min=0), np.arange(10), :3]
    assert ((lag[last] >= lags[None, :, None]) | ~live[:, None]).all()
    folder = Path.home() / ".awpy"
    meta = (folder / "maps/map-data.json").read_bytes()
    info = json.loads(meta)
    checks = json.loads((Path(__file__).resolve().parents[1] / "chimera13/geometry.json").read_text())
    # Independent checks on prior anchor in-zone locations and observed plants.
    zone = np.load(OUT / "zones-local.npy", mmap_mode="r")[r, -1].astype(bool)
    with np.load(OUT / "gapbombclock-local.npz") as z:
        np.testing.assert_array_equal(z["r"], r)
        planted, xyz = z["planted"], z["xyz"]
    dist = np.zeros((len(r), 2, 4, 10, 2), np.float32)
    nav = np.zeros(dist.shape[:-1], bool)
    rows = []
    for m, ix in d.iloc[r].groupby("map").indices.items():
        path = folder / "navs" / f"de_{m}.json"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == checks[m]["sha256"]
        tree, adj = graph(path)
        settings = info["de_" + m]
        err, index = tree.query(pos[ix])
        valid = live[ix, None, :]
        roots = list(sites(m, tree.data, settings))
        zonepos = h[r[ix], -1, :, :3][zone[ix]]
        plants = xyz[ix][planted[ix]]
        sites_tree = cKDTree(tree.data[np.concatenate(roots)])
        anchor = sites_tree.query(zonepos)[0]
        check = sites_tree.query(plants)[0]
        for k, s in enumerate(roots):
            direct = cKDTree(tree.data[s]).query(pos[ix])[0]
            length = dijkstra(adj.T, indices=s, min_only=True)[index]
            good = valid & (err < 180) & np.isfinite(length)
            route = np.where(good, np.maximum(direct, length), direct)
            dist[ix, k] = np.stack([route, direct], axis=-1) * valid[..., None]
            nav[ix, k] = good
        rows.append(
            dict(
                map=m,
                n=len(ix),
                first=len(roots[0]),
                second=len(roots[1]),
                live=live[ix].sum(),
                fallback=(~nav[ix] & valid[:, None]).sum(),
                in_zone=len(anchor),
                in_zone_close=(anchor <= 200).sum(),
                plants=len(check),
                plant_close=(check <= 200).sum(),
                map_metadata_sha256=hashlib.sha256(meta).hexdigest(),
            )
        )
    assert sum(v["n"] for v in rows) == len(r)
    assert np.isfinite(dist).all() and (dist[..., 0] >= dist[..., 1]).all()
    assert not dist.transpose(0, 3, 1, 2, 4)[~live].any()
    np.savez_compressed(OUT / "gapradar-local.npz", r=r, dist=dist, nav=nav, live=live, lags=lags)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "gapradar.csv", index=False)
    print(frame.iloc[:, :-1].to_string(index=False))


if __name__ == "__main__":
    main()
