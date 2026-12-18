"""Approximate control of navigable space and high-traffic paths on anonymous maps."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from history16 import OUT, development
from pairpaths16 import graph
from scipy.sparse.csgraph import dijkstra
from scipy.special import expit


def anchors(tree, adj, k=128, start=None):
    # Deterministic farthest-point sampling in world space.
    xyz = tree.data
    seed = np.argmin(np.linalg.norm(xyz - xyz.mean(0), axis=1)) if start is None else start
    selected = []
    radius = np.full(len(xyz), np.inf)
    for _ in range(k):
        selected.append(seed)
        radius = np.minimum(radius, np.linalg.norm(xyz - xyz[seed], axis=1))
        seed = radius.argmax()
    nodes = np.array(selected)
    route, pred = dijkstra(adj.T, indices=nodes, return_predecessors=True)
    # Approximate betweenness by tracing a shortest path for each ordered pair.
    count = np.zeros(len(xyz))
    for dest, parents in zip(nodes, pred, strict=True):
        for start in nodes:
            cur = parents[start]
            while cur >= 0 and cur != dest:
                count[cur] += 1
                cur = parents[cur]
    near = tree.__class__(xyz[nodes]).query(xyz)[1]
    central = np.bincount(near, weights=count, minlength=k)
    return xyz[nodes].astype("f"), route.T.astype("f"), central / central.sum()


def summarize(dist, weights):
    n = len(dist)
    team = dist.reshape(n, 2, 5, -1)
    first = np.partition(team, 1, axis=2)[:, :, :2]
    a, b = first[:, :, 0], first[:, :, 1]
    control = expit((a[:, ::-1] - a) / 250)
    # Control lost if the earliest arriving player is unavailable.
    loss = control - expit((a[:, ::-1] - b) / 250)
    frontier = 4 * control * (1 - control) * np.exp(-a / 1200)
    backup = expit((a[:, ::-1] - b) / 250)
    owner = team.argmin(2)
    only = (owner[:, :, None, :] == np.arange(5)[None, None, :, None]) * loss[:, :, None, :]
    out = []
    for w in weights:
        v = (only * w).sum(3)
        out.append(
            np.stack(
                [(control * w).sum(2), (frontier * w).sum(2), (frontier * w * backup).sum(2), v.sum(2), v.max(2)], 2
            )
        )
    return np.stack(out, 1)


def main():
    d, h, _, _ = development()
    checks = json.loads((Path(__file__).resolve().parents[1] / "chimera13/geometry.json").read_text())
    out = np.full((len(d), 3, 2, 3, 2, 5), np.nan, "f")
    rows = []
    for name, ix in d.groupby("map").indices.items():
        path = Path.home() / ".awpy/navs" / f"de_{name}.json"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == checks[name]["sha256"]
        tree, adj = graph(path)
        targets, table, central = anchors(tree, adj)
        weights = np.stack([np.ones(len(central)) / len(central), central, np.roll(central, 37)]).astype("f")
        rows.append(
            dict(
                map=name,
                windows=len(ix),
                anchors=len(central),
                effective=1 / (central @ central),
                largest=central.max(),
            )
        )
        for start in range(0, len(ix), 256):
            r = ix[start : start + 256]
            live = h[r, -1, :, 5] > 0
            assert live[:, :5].any(1).all() and live[:, 5:].any(1).all()
            for k, t in enumerate((-5, -3, -1)):
                x = h[r, t, :, :3]
                err, node = tree.query(x)
                line = np.linalg.norm(x[:, :, None, :] - targets, axis=3)
                nav = table[node]
                directed = np.where((err[:, :, None] < 180) & np.isfinite(nav), np.maximum(line, nav), line)
                for m, dist in enumerate((line, directed)):
                    out[r, k, m] = summarize(np.where(live[:, :, None], dist, 1e5), weights)
    assert np.isfinite(out).all()
    np.testing.assert_allclose(out[..., 0].sum(-1), 1, atol=2e-6)
    np.save(OUT / "territory-local.npy", out)
    pd.DataFrame(rows).to_csv(OUT / "territory.csv", index=False)


if __name__ == "__main__":
    main()
