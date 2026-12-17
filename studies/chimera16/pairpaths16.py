"""Cache directed and undirected navigation detours from historical snapshots."""

import hashlib
import json
from pathlib import Path

import numpy as np
from history16 import OUT, development
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree


def graph(path):
    areas = list(json.loads(path.read_text())["areas"].values())
    ids = {a["area_id"]: i for i, a in enumerate(areas)}
    centers = np.array([np.mean([[c["x"], c["y"], c["z"]] for c in a["corners"]], axis=0) for a in areas])
    links = {(i, ids[k]) for i, a in enumerate(areas) for k in a["connections"] if k in ids}
    i, j = np.asarray(sorted(links)).T
    cost = np.linalg.norm(centers[i] - centers[j], axis=1)
    adj = csr_matrix((cost, (i, j)), shape=(len(areas), len(areas)))
    return cKDTree(centers), adj


def main():
    d, h, _, _ = development()
    ref = json.loads((Path(__file__).resolve().parents[1] / "chimera13/geometry.json").read_text())
    out = np.full((len(d), 2, 10, 10, 5), np.nan, dtype=np.float32)
    for name, ix in d.groupby("map").indices.items():
        path = Path.home() / ".awpy/navs" / f"de_{name}.json"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == ref[name]["sha256"]
        tree, adj = graph(path)
        xyz = h[ix, -3::2, :, :3].reshape(-1, 10, 3)
        error, node = tree.query(xyz)
        direct = np.linalg.norm(xyz[:, :, None] - xyz[:, None, :], axis=-1)
        ok = (error[:, :, None] < 180) & (error[:, None, :] < 180)
        distances = []
        for directed in (False, True):
            paths = dijkstra(adj, directed=directed).astype(np.float32)
            dist = paths[node[:, :, None], node[:, None, :]]
            trusted = ok & np.isfinite(dist)
            fallback = direct if not directed else distances[0]
            distances.extend([np.where(trusted, np.maximum(dist, direct), fallback), trusted])
        out[ix] = np.stack([direct, *distances], -1).reshape(-1, 2, 10, 10, 5)
        print(name, flush=True)
    assert np.isfinite(out).all()
    np.testing.assert_allclose(out[:, -1, 5:, 5:, 1], np.load(OUT / "ctpaths-local.npy"), atol=1e-4)
    assert (out[..., 3] + 1e-3 >= out[..., 1]).all()
    np.save(OUT / "pairpaths-local.npy", out)


if __name__ == "__main__":
    main()
