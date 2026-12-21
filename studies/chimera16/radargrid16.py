"""Map-only site distances for development snapshots in development() order.

Same static sites and directed travel rule as gapradar16. Only survivors
at cutoff have values, at all five half-second poses from -2s to cutoff.
Distance axes: snapshot, site, time, player, route/straight line. A route
with no acceptable nav snap uses straight-line distance, nav=False.
Zone flags and sampled-death data below are diagnostic checks only.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from gapradar16 import sites
from gapreplytiming16 import timeline
from gapsitegrid16 import routes
from history16 import OUT, development, load_forecasts
from pairpaths16 import graph

LAGS = np.array([128, 96, 64, 32, 0])


def compare(h, dist, nav):
    """Exact same-clock comparisons with the older death-based grid."""
    t = timeline(h)
    with np.load(OUT / "gapradar-local.npz") as old:
        r, lag, live = old["r"], old["lags"], old["live"]
        prev, ok = old["dist"], old["nav"]
    np.testing.assert_array_equal(r, np.flatnonzero(t["first_tick"] > 0))
    with np.load(OUT / "gaplivecache-local.npz") as z:
        np.testing.assert_array_equal(r, z["r"])
        x = z["x"][:, np.searchsorted(-z["lags"], -lag)]
    a, b, c = np.where(t["first_tick"][r, None, None] + LAGS[None, :, None] == lag[None, None, :])
    check = live[a] & (x[a, c, :, 5] > 0)
    pos = h[r[a], b - len(LAGS), :, :3]
    match = (x[a, c, :, :3] == pos).all(2) & check
    s, p = np.where(match)
    np.testing.assert_array_equal(dist[r[a[s]], :, b[s], p], prev[a[s], :, c[s], p])
    np.testing.assert_array_equal(nav[r[a[s]], :, b[s], p], ok[a[s], :, c[s], p])
    assert len(s) > 0
    return tuple(np.bincount(r[a], q.sum(1), minlength=len(h)).astype(int) for q in (check, match))


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    x = h[:, -len(LAGS) :]
    live = x[:, -1, :, 5] > 0
    xyz = x[..., :3]
    assert len(d) == 29258 and np.isfinite(xyz).all()
    assert not (live[:, None] & ((x[..., 5] <= 0) | (xyz == 0).all(3))).any()
    dist = np.zeros((len(d), 2, len(LAGS), 10, 2), np.float32)
    nav = np.zeros(dist.shape[:-1], bool)
    folder = Path.home() / ".awpy"
    meta = (folder / "maps/map-data.json").read_bytes()
    digest = hashlib.sha256(meta).hexdigest()
    info = json.loads(meta)
    hashes = json.loads((Path(__file__).resolve().parents[1] / "chimera13/geometry.json").read_text())
    old = pd.read_csv(OUT / "gapradar.csv").set_index("map")
    assert old.map_metadata_sha256.eq(digest).all()
    floors = {}
    for m, ix in d.groupby("map").indices.items():
        path = folder / "navs" / f"de_{m}.json"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == hashes[m]["sha256"]
        tree, adj = graph(path)
        cfg = info["de_" + m]
        roots = list(sites(m, tree.data, cfg))
        np.testing.assert_array_equal([len(s) for s in roots], old.loc[m, ["first", "second"]].to_numpy())
        assert not np.intersect1d(*roots).size
        if m == "nuke":
            assert tree.data[roots[1], 2].max() < cfg["lower_level_max_units"] <= tree.data[roots[0], 2].min()
        if m == "vertigo":
            assert tree.data[np.concatenate(roots), 2].min() >= cfg["lower_level_max_units"]
        if m == "overpass":
            assert tree.data[roots[0], 2].min() > 400
        for site, ids in enumerate(roots):
            val, ok = routes(tree, adj, ids, xyz[ix])
            dist[ix, site] = val * live[ix, None, :, None]
            nav[ix, site] = ok & live[ix, None, :]
        floors[m] = {
            f"site{k}_{key}_z": func(tree.data[s, 2])
            for k, s in enumerate(roots)
            for key, func in (("min", np.min), ("max", np.max))
        }
    assert np.isfinite(dist).all() and (dist[..., 0] >= dist[..., 1]).all()
    assert np.array_equal((dist > 0).all((1, 2, 4)), live)
    assert not (dist * ~live[:, None, None, :, None]).any()
    np.testing.assert_array_equal(dist[..., 0][~nav], dist[..., 1][~nav])
    checked, matched = compare(h, dist, nav)
    zone = np.load(OUT / "zones-local.npy", mmap_mode="r")[:, -1].astype(bool) & live
    rows = []
    for split, test in [("scored", np.arange(len(d)) < n), ("extra", np.arange(len(d)) >= n)]:
        for m, ix in d.groupby("map").indices.items():
            ix = ix[test[ix]]
            if not len(ix):
                continue
            current = dist[ix, :, -1]
            close = current.min(1)
            valid = live[ix]
            inside = zone[ix]
            different = current[..., 0].argmin(1) != current[..., 1].argmin(1)
            floor_wrong = 0
            if m == "nuke":
                lower = xyz[ix, -1, :, 2] < info["de_nuke"]["lower_level_max_units"]
                floor_wrong = ((lower != current[..., 1].argmin(1)) & inside).sum()
            rows.append(
                dict(
                    split=split,
                    map=m,
                    windows=len(ix),
                    live=valid.sum(),
                    pose_sites=valid.sum() * 2 * len(LAGS),
                    fallback=valid.sum() * 2 * len(LAGS) - nav[ix].sum(),
                    live_both_nav=nav[ix, :, -1].all(1).sum(),
                    inside=inside.sum(),
                    inside_line_200=(inside & (close[..., 1] <= 200)).sum(),
                    inside_route_200=(inside & (close[..., 0] <= 200)).sum(),
                    inside_route_over900=(inside & (close[..., 0] > 900)).sum(),
                    route_line_disagree=(valid & different).sum(),
                    inside_disagree=(inside & different).sum(),
                    nuke_wrong_floor=floor_wrong,
                    common_clock=checked[ix].sum(),
                    exact_pose=matched[ix].sum(),
                    **floors[m],
                    map_metadata_sha256=digest,
                )
            )
    df = pd.DataFrame(rows)
    assert df.windows.sum() == len(d)
    print(df.groupby("split").sum(numeric_only=True).iloc[:, :13].T.to_string())
    df.to_csv(OUT / "radargrid.csv", index=False)
    np.savez_compressed(OUT / "radargrid-local.npz", dist=dist, nav=nav, live=live, lags=LAGS)


if __name__ == "__main__":
    main()
