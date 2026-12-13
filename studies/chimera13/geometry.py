"""Approximate replay distances from AWPy navigation-area centers and connectivity."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

ROOT = Path("outputs/chimera12")
OUT = Path("outputs/chimera13")


def graph(path):
    areas = list(json.loads(path.read_text())["areas"].values())
    ids = {a["area_id"]: i for i, a in enumerate(areas)}
    centers = np.array([np.mean([[c["x"], c["y"], c["z"]] for c in a["corners"]], axis=0) for a in areas])
    links = {(i, ids[k]) for i, a in enumerate(areas) for k in a["connections"] if k in ids}
    i, j = np.asarray(sorted(links)).T
    cost = np.linalg.norm(centers[i] - centers[j], axis=1)
    adj = csr_matrix((cost, (i, j)), shape=(len(areas), len(areas)))
    return cKDTree(centers), dijkstra(adj, directed=False).astype(np.float32)


def distances(x, tree, paths):
    xyz = x[..., :3]
    alive = x[..., 5] > 0
    error, node = tree.query(xyz)
    route = paths[node[:, :, None], node[:, None, :]]
    direct = np.linalg.norm(xyz[:, :, None] - xyz[:, None, :], axis=-1)
    trust = np.isfinite(route) & (error[:, :, None] < 180) & (error[:, None, :] < 180)
    dist = np.where(trust, np.maximum(route, direct), direct) / 1500
    same = np.arange(10)[:, None] // 5 == np.arange(10)[None, :] // 5
    values = []
    for group in [same & ~np.eye(10, dtype=bool), ~same]:
        mask = group & alive[:, None, :]
        values.extend([np.where(mask, dist, 5).min(2).clip(max=3), (dist * mask).sum(2) / mask.sum(2).clip(min=1)])
    valid = alive[:, :, None] & alive[:, None, :] & np.triu(np.ones((10, 10), bool), k=1)
    return np.stack(values, -1) * alive[..., None], np.array(
        [valid.sum(), (valid & trust).sum(), (valid & trust & (route > direct + 100)).sum()]
    )


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    folders = [ROOT, ROOT / "extra"]
    d = pd.concat([pd.read_csv(p / "rows.csv") for p in folders], ignore_index=True)
    h = np.concatenate([np.load(p / "history.npy") for p in folders])
    output = np.zeros((*h.shape[:3], 4), dtype="float32")
    audit = {}
    for name, r in d.groupby("map"):
        path = Path.home() / ".awpy/navs" / f"de_{name}.json"
        tree, paths = graph(path)
        counts = np.zeros(3, dtype=int)
        for ix in np.array_split(r.index.to_numpy(), max(1, len(r) // 128)):
            f, n = distances(h[ix].reshape(-1, 10, 14), tree, paths)
            output[ix] = f.reshape(-1, 17, 10, 4)
            counts += n
        audit[name] = dict(
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            areas=tree.n,
            pairs=int(counts[0]),
            usable=int(counts[1]),
            longer_by_100=int(counts[2]),
        )
        print(name, counts, flush=True)
    assert np.isfinite(output).all()
    reference = json.loads(Path(__file__).with_name("geometry.json").read_text())
    if audit != reference:
        raise ValueError("Navigation files or replay coverage differ from locked geometry.json")
    np.save(OUT / "routes.npy", output)
    (OUT / "geometry.json").write_text(json.dumps(audit, indent=2) + "\n")


if __name__ == "__main__":
    main()
