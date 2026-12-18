"""Distances to prior rounds' plant locations, available online even on unseen maps."""

import hashlib
import json
from pathlib import Path

import numpy as np
from history16 import DEST, OUT, development
from pairpaths16 import graph
from scipy.sparse.csgraph import dijkstra


def main():
    d, h, _, _ = development()
    carrier = np.load(OUT / "inventory-local.npy", mmap_mode="r")[:, -1, :5, 0]
    dist = np.zeros((len(d), 5, 10, 2), dtype="f")
    source = np.zeros(len(d), int)
    hashes = json.loads((Path(__file__).resolve().parents[1] / "chimera13/geometry.json").read_text())
    for name, rows in d.groupby("map"):
        path = Path.home() / ".awpy/navs" / f"de_{name}.json"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == hashes[name]["sha256"]
        tree, adj = graph(path)
        for (series, demo), group in rows.groupby(["series", "demo"]):
            log = np.load(DEST / "clock_local" / f"{series}_{demo}.npy")
            for number, chunk in group.groupby("round"):
                prior = log[: number - 1]
                known = np.flatnonzero(np.isfinite(prior).all(1))
                ix = chunk.index.to_numpy()
                ix = ix[(carrier[ix].sum(1) == 1) & (h[ix, -1, 0, 13] == 0)]
                if not len(known) or not len(ix):
                    continue
                anchors = prior[known, 1:]
                err, ends = tree.query(anchors)
                paths = dijkstra(adj.T, directed=True, indices=ends)
                x = h[ix, -5:, :, :3]
                error, nodes = tree.query(x)
                nav = paths[:, nodes]
                direct = np.linalg.norm(x[None] - anchors[:, None, None, None], axis=-1)
                trusted = np.isfinite(nav) & (err[:, None, None, None] < 180) & (error[None] < 180)
                length = np.where(trusted, np.maximum(direct, nav), direct)
                row = np.arange(len(ix))
                pick = length[:, row, -1, carrier[ix].argmax(1)].argmin(0)
                source[ix] = known[pick] + 1
                dist[ix] = np.stack([length[pick, row], direct[pick, row]], -1)
        print(name, (source[rows.index] > 0).sum(), flush=True)
    assert (source < d["round"].to_numpy()).all()
    assert np.isfinite(dist).all() and (dist[..., 0] >= dist[..., 1]).all()
    np.savez(OUT / "priorzone-local.npz", dist=dist[:, ::2], exact=dist, source=source)


if __name__ == "__main__":
    main()
