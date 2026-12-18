"""Learn two anonymous objective regions from completed rounds of the same demo."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from history16 import DEST, OUT, development, load_forecasts
from pairpaths16 import graph
from scipy.sparse.csgraph import dijkstra


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    zone = np.load(OUT / "zones-local.npy", mmap_mode="r").astype(bool)
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[:, -1, :5, 0]
    eligible = (inv.sum(1) == 1) & (h[:, -1, 0, 13] == 0)
    source = np.zeros(len(h), int)
    dist = np.zeros((len(h), 2, 3, 10, 2), "f")
    hashes = json.loads((Path(__file__).resolve().parents[1] / "chimera13/geometry.json").read_text())
    for name, frame in d.groupby("map"):
        path = Path.home() / ".awpy/navs" / f"de_{name}.json"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == hashes[name]["sha256"]
        tree, adj = graph(path)
        for (series, demo), rows in frame.groupby(["series", "demo"]):
            log = np.load(DEST / "clock_local" / f"{series}_{demo}.npy")
            points = []
            for number, group in rows.groupby("round", sort=True):
                ix = group.index.to_numpy()
                use = ix[eligible[ix]]
                if points and len(use):
                    anchors = np.unique(np.vstack(points), axis=0)
                    err, ids = tree.query(anchors)
                    ids = np.unique(ids[err < 180])
                    if len(ids) >= 2:
                        sep = dijkstra(adj, directed=False, indices=ids)[:, ids]
                        i, j = np.unravel_index(sep.argmax(), sep.shape)
                        if 900 < sep[i, j] < np.inf:
                            cluster = sep[i] > sep[j]
                            xyz = h[use, -5::2, :, :3]
                            error, node = tree.query(xyz)
                            for k in (0, 1):
                                roots = ids[cluster == k]
                                paths = dijkstra(adj.T, indices=roots, min_only=True)
                                line = tree.__class__(tree.data[roots]).query(xyz)[0]
                                nav = paths[node]
                                val = np.where((error < 180) & np.isfinite(nav), np.maximum(nav, line), line)
                                dist[use, k] = np.stack([val, line], -1)
                            source[use] = number - 1
                # Append this round only after all its predictions are built.
                if zone[ix].any():
                    points.append(h[ix, :, :, :3][zone[ix]])
                if np.isfinite(log[number - 1]).all():
                    points.append(log[number - 1, 1:][None])
        print(name, flush=True)
    assert (source < d["round"].to_numpy()).all()
    np.savez(OUT / "forkpath-local.npz", dist=dist, source=source)
    r = np.flatnonzero(source[:n] > 0)
    c = inv[r].argmax(1)
    near = dist[r, :, -1, c, 0].min(1)
    within = zone[r, -1, c]
    old = np.load(OUT / "priorzone-local.npz")
    rows = []
    for name, group in [("all", np.ones(len(r), bool))] + [
        (m, d.iloc[r]["map"].to_numpy() == m) for m in sorted(d["map"].unique())
    ]:
        a = group & within
        b = a & (old["source"][r] > 0)
        rows.append(
            dict(
                map=name,
                windows=group.sum(),
                inside=a.sum(),
                over900=(near[a] > 900).sum(),
                shared=b.sum(),
                old_over900=(old["dist"][r[b], -1, c[b], 0] > 900).sum(),
                new_over900=(near[b] > 900).sum(),
            )
        )
    pd.DataFrame(rows).to_csv(OUT / "forkpath.csv", index=False)


if __name__ == "__main__":
    main()
