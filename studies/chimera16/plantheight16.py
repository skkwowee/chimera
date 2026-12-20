"""Nuke carrier-to-region geometry. Heights use the closest 3D nav center
in each historical region. Future plant labels only define audit subgroups.
"""

import numpy as np
import pandas as pd
from forkpath16 import regions
from history16 import OUT, development, load_forecasts
from scipy.sparse.csgraph import dijkstra


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    zone = np.load(OUT / "zones-local.npy", mmap_mode="r").astype(bool)
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[:, -1, :5, 0]
    cache = np.load(OUT / "forkpath-local.npz")
    labels = np.load(OUT / "plantregion-local.npz")
    frame = d[d["map"] == "nuke"]
    ix = np.flatnonzero((cache["source"] > 0) & (d["map"].to_numpy() == "nuke"))
    raw = np.full((len(d), 2), np.nan)
    snap = np.full(len(d), np.nan)
    dz = raw.copy()
    line = raw.copy()
    for _, tree, adj, use, _number, groups in regions(frame, h, zone, inv):
        xyz = h[use, -1, inv[use].argmax(1), :3]
        snap[use], node = tree.query(xyz)
        for k, roots in enumerate(groups):
            raw[use, k] = dijkstra(adj.T, indices=roots, min_only=True)[node]
            line[use, k], j = tree.__class__(tree.data[roots]).query(xyz)
            dz[use, k] = abs(xyz[:, 2] - tree.data[roots[j], 2])
    assert np.array_equal(np.flatnonzero(np.isfinite(snap)), ix)
    raw, snap, dz, line = raw[ix], snap[ix], dz[ix], line[ix]
    fail = (snap[:, None] >= 180) | ~np.isfinite(raw)
    path = np.where(fail, line, np.maximum(raw, line))
    c = inv[ix].argmax(1)
    np.testing.assert_allclose(cache["dist"][ix, :, -1, c], np.stack([path, line], -1), atol=0.001)
    inside = zone[ix, -1, c]
    r = np.arange(len(ix))
    near = path.argmin(1)
    direct = line.argmin(1)
    plant = labels["delay"][ix] <= 20
    far = plant & (labels["region"][ix] != near)
    rows = []
    for split, mask in [("scored", ix < n), ("extra", ix >= n)]:
        for name, s in dict(
            all=mask,
            inside=inside,
            inside_plant20=inside & plant,
            inside_far20=inside & far,
            trusted_plant20=plant & labels["trusted"][ix],
            path_over900=path.min(1) > 900,
            line_close_path_far=(line.min(1) <= 600) & (path.min(1) > 900),
            disagree=near != direct,
            plant20=plant,
            far_plant20=far,
            trusted_far20=far & labels["trusted"][ix],
        ).items():
            a = mask & s
            if not a.any():
                continue

            def med(x, a=a):
                return round(float(np.median(x[a])), 1)

            rows.append(
                dict(
                    split=split,
                    scope=name,
                    windows=a.sum(),
                    rounds=len(d.iloc[ix[a]].drop_duplicates(["series", "demo", "round"])),
                    inside=inside[a].sum(),
                    over900=(path[a].min(1) > 900).sum(),
                    snap_bad=(snap[a] >= 180).sum(),
                    unreachable=(~np.isfinite(raw[a])).any(1).sum(),
                    fallback=fail[a].any(1).sum(),
                    fallback_near=fail[r, near][a].sum(),
                    median_snap=med(snap),
                    median_path=med(path.min(1)),
                    median_line=med(line.min(1)),
                    median_detour=med(path.min(1) - line.min(1)),
                    median_path_dz=med(dz[r, near]),
                    median_line_dz=med(dz[r, direct]),
                    median_far_dz=med(dz[r, 1 - near]),
                    line_dz180=(dz[r, direct][a] >= 180).sum(),
                    path_dz180=(dz[r, near][a] >= 180).sum(),
                    disagree=(near[a] != direct[a]).sum(),
                    plant20=plant[a].sum(),
                    far20=far[a].sum(),
                    line_correct=(plant & a & (labels["region"][ix] == direct)).sum(),
                )
            )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "plantheight.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
