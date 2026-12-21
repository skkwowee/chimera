"""Directed distance to two anonymous past objective regions at a first death.

Reuse forkpath16 grouping, ordering and eligibility at the snapshot anchor.
Regions incorporate only rounds completed earlier in that same demo. The
anchor had one T carrier and no plant. Neither condition is asserted to
still hold at the death. No carrier identity or future plant enters this
feature cache. Region IDs are local to a round, not global bombsite names.

dist axes: gaplivecache row, site, pose time, player, route/straight line.
Only end-of-tick survivors are represented throughout. Unavailable rows or
dead slots use zero. nav is false on Euclidean fallback. Missing historical
poses can only use earlier observations. Audit plant labels after extraction.
"""

import numpy as np
import pandas as pd
from forkpath16 import regions
from history16 import DEST, OUT, development, load_forecasts
from scipy.sparse.csgraph import dijkstra

LAGS = np.array([128, 64, 32, 0])


def poses():
    with np.load(OUT / "gaplivecache-local.npz") as z:
        r, x, lag = z["r"], z["x"], z["lags"]
    assert (np.diff(r) > 0).all() and (np.diff(lag) < 0).all() and lag[-1] == 0
    live = x[:, -1, :, 5] > 0
    hist = np.maximum.accumulate(np.where(x[..., 5] > 0, np.arange(len(lag))[None, :, None], -1), axis=1)
    want = np.array([np.flatnonzero(lag == v).item() for v in LAGS])
    sample = hist[:, want]
    mask = np.broadcast_to(live[:, None, :], sample.shape)
    assert (sample[mask] >= 0).all()
    age = lag[sample.clip(min=0)]
    assert ((age >= LAGS[None, :, None]) | ~mask).all()
    xyz = x[np.arange(len(r))[:, None, None], sample.clip(min=0), np.arange(10), :3]
    assert np.isfinite(xyz).all()
    return r, live, xyz, np.where(mask, age, -1), x[:, -1, :, 13].max(1) > 0


def routes(tree, adj, roots, xyz):
    err, node = tree.query(xyz)
    path = dijkstra(adj.T, indices=roots, min_only=True)[node]
    line = tree.__class__(tree.data[roots]).query(xyz)[0]
    ok = (err < 180) & np.isfinite(path)
    return np.stack([np.where(ok, np.maximum(path, line), line), line], -1), ok


def build(d, h, r, live, xyz):
    zone = np.load(OUT / "zones-local.npy", mmap_mode="r").astype(bool)
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[:, -1, :5, 0]
    with np.load(OUT / "forkpath-local.npz") as z:
        old = z["dist"]
        source = z["source"][r]
    index = np.full(len(d), -1)
    index[r] = np.arange(len(r))
    anchors = []
    found = np.zeros(len(r), int)
    dist = np.zeros((len(r), 2, len(LAGS), 10, 2), "f")
    nav = np.zeros(dist.shape[:-1], bool)
    for _, tree, adj, use, number, groups in regions(d, h, zone, inv):
        ix = index[use]
        ix = ix[ix >= 0]
        if not len(ix):
            continue
        assert not found[ix].any()
        found[ix] = number - 1
        anchors.append((ix, [tree.data[roots] for roots in groups]))
        # Replay the anchor and require exact agreement before accepting
        # each anonymous site's distances at the four new pose times.
        check = h[r[ix], -5::2, :, :3]
        batch = np.concatenate([check, xyz[ix]], axis=1)
        for site, roots in enumerate(groups):
            val, ok = routes(tree, adj, roots, batch)
            np.testing.assert_array_equal(val[:, :3].astype("f"), old[r[ix], site])
            dist[ix, site] = val[:, 3:] * live[ix, None, :, None]
            nav[ix, site] = ok[:, 3:] & live[ix, None, :]
    np.testing.assert_array_equal(found, source)
    assert (source < d["round"].to_numpy()[r]).all()
    assert np.isfinite(dist).all() and (dist[..., 0] >= dist[..., 1]).all()
    return source, dist, nav, anchors


def audit(d, r, source, live, dist, nav, age, planted, n, anchors):
    # Future labels only for aggregate counts. The exact same site ordering
    # has already been checked against the anchor positions for both sites.
    with np.load(OUT / "plantregion-local.npz") as z:
        region = z["region"][r]
        trusted = z["trusted"][r]
        delay = z["delay"][r]
        finite = np.isfinite(delay)
    events = np.full((len(r), 4), np.nan)
    for (series, demo), ix in d.iloc[r].groupby(["series", "demo"]).indices.items():
        log = np.load(DEST / "clock_local" / f"{series}_{demo}.npy")
        events[ix] = log[d["round"].to_numpy()[r[ix]] - 1]
    offset = events[:, 0] / 64 - d.seconds.to_numpy()[r]
    np.testing.assert_array_equal(np.where(offset > 0, offset, np.inf), delay)
    # Independent brute-force Euclidean assignment using the same prior roots.
    line = np.full((len(r), 2), np.inf)
    for ix, groups in anchors:
        selected = ix[finite[ix]]
        for site, roots in enumerate(groups):
            line[selected, site] = np.linalg.norm(events[selected, None, 1:] - roots[None], axis=2).min(1)
    assigned = np.isfinite(line).all(1)
    np.testing.assert_array_equal(region, np.where(assigned, line.argmin(1), -1))
    np.testing.assert_array_equal(
        trusted[assigned], (line[assigned].min(1) <= 600) & (np.ptp(line[assigned], axis=1) >= 300)
    )
    available = source > 0
    np.testing.assert_array_equal(region >= 0, available & finite)
    assert not (trusted & (region < 0)).any()
    records = []
    masks = {"all": np.ones(len(r), bool)}
    for name in sorted(d["map"].unique()):
        masks[name] = d["map"].to_numpy()[r] == name
    for split, test in [("scored", r < n), ("extra", r >= n)]:
        for name, mask in masks.items():
            select = mask & test
            if not select.any():
                continue
            use = select & available
            valid = live & use[:, None]
            records.append(
                dict(
                    split=split,
                    map=name,
                    openings=select.sum(),
                    coverage=use.sum(),
                    covered_preplant=(use & ~planted).sum(),
                    planted_by_death=(use & planted).sum(),
                    carrier_anchor_plant_labels=(use & finite).sum(),
                    trusted_not_yet_planted=(use & trusted & ~planted).sum(),
                    trusted_labels=(use & trusted).sum(),
                    group_zero=(use & (region == 0)).sum(),
                    group_one=(use & (region == 1)).sum(),
                    survivors=live[select].sum(),
                    covered_survivors=valid.sum(),
                    both_nav_now=nav[:, :, -1].all(1)[valid].sum(),
                    both_nav_every_pose=nav.all((1, 2))[valid].sum(),
                    covered_pose_sites=valid.sum() * 2 * len(LAGS),
                    fallback=valid.sum() * 2 * len(LAGS) - nav[use].sum(),
                    older_pose=((age > LAGS[None, :, None]) & valid[:, None, :]).sum(),
                    anchor_values_verified=use.sum() * 2 * 3 * 10 * 2,
                    mean_shortest_route=dist[:, :, -1, :, 0].min(1)[valid].mean() if valid.any() else None,
                )
            )
    out = pd.DataFrame(records)
    out.to_csv(OUT / "gapsitegrid.csv", index=False)
    print(out.query("map=='all'").T.to_string())


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    r, live, xyz, age, planted = poses()
    source, dist, nav, anchors = build(d, h, r, live, xyz)
    audit(d, r, source, live, dist, nav, age, planted, n, anchors)
    np.savez_compressed(
        OUT / "gapsitegrid-local.npz", r=r, live=live, dist=dist, nav=nav, source=source, lags=LAGS, age=age
    )


if __name__ == "__main__":
    main()
