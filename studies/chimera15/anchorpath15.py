"""Compare 3D displacement and directed navigation distance from initial replay positions."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from checksubstitute15 import interval
from densemarks15 import views
from markshift15 import update
from openingref15 import predict
from quietgate15 import gate
from repeatimpact15 import references
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from stackmark15 import inputs
from swing15 import DEST, weights


def graph(name):
    path = Path.home() / ".awpy/navs" / f"de_{name}.json"
    areas = list(json.loads(path.read_text())["areas"].values())
    ids = {a["area_id"]: i for i, a in enumerate(areas)}
    xyz = np.array([[list(map(c.get, ("x", "y", "z"))) for c in a["corners"]] for a in areas], dtype=object)
    centers = np.array([np.asarray(v, dtype=float).mean(0) for v in xyz])
    links = {(i, ids[j]) for i, a in enumerate(areas) for j in a["connections"] if j in ids}
    i, j = np.asarray(sorted(links)).T
    cost = np.linalg.norm(centers[i] - centers[j], axis=1)
    adj = csr_matrix((cost, (i, j)), shape=(len(areas), len(areas)))
    return cKDTree(centers), adj


def summary(cost, mask):
    # Each row uses the currently active players and the initial positions of their side.
    allowed = mask[:, None]
    avg = (cost * allowed).sum((3, 4)) / allowed.sum((3, 4))
    peak = (cost * allowed).max((3, 4))
    return np.stack([avg, peak], axis=-1).reshape(len(cost), -1)


def paths(d, h):
    first = d.groupby(["series", "demo", "round"])["seconds"].transform("idxmin").to_numpy()
    assert np.array_equal(d.index.to_numpy(), np.arange(len(d)))
    assert (d.seconds.to_numpy()[first] <= d.seconds.to_numpy()).all()
    blocks = {key: np.zeros((len(h), 20)) for key in ("direct", "forward", "backward", "undirected")}
    audit = []
    for name, rows in d.groupby("map"):
        tree, adj = graph(name)
        ix = rows.index.to_numpy()
        pos = h[ix, ::4, :, :3].reshape(-1, 5, 2, 5, 3)
        start = h[first[ix], 0, :, :3].reshape(-1, 2, 5, 3)
        live = (h[ix, -1, :, 5] > 0).reshape(-1, 2, 5)
        available = (h[first[ix], 0, :, 5] > 0).reshape(-1, 2, 5)
        mask = live[:, :, :, None] & available[:, :, None, :]
        assert mask.any((2, 3)).all()
        error, node = tree.query(pos)
        err, src = tree.query(start)
        unique, mapping = np.unique(src, return_inverse=True)
        mapping = mapping.reshape(src.shape)
        direct = np.linalg.norm(pos[..., None, :] - start[:, None, :, None, :, :], axis=-1)
        blocks["direct"][ix] = summary(direct, mask)
        counts = {}
        for key, mat, directed in (
            ("forward", adj, True),
            ("backward", adj.T.tocsr(), True),
            ("undirected", adj, False),
        ):
            table = dijkstra(mat, directed=directed, indices=unique)
            route = table[mapping[:, None, :, None, :], node[..., None]]
            trust = (error[..., None] < 180) & (err[:, None, :, None, :] < 180) & np.isfinite(route)
            value = np.where(trust, np.maximum(route, direct), direct)
            assert np.isfinite(value).all() and (value >= direct).all()
            blocks[key][ix] = summary(value, mask)
            counts[key] = int((trust & mask[:, None]).sum())
        audit.append(dict(map=name, windows=len(ix), pairs=int(mask.sum() * 5), **counts))
        print(name, len(ix), flush=True)
    return blocks, pd.DataFrame(audit)


def main():
    d, h, y, dev, m, x = inputs()
    n = len(dev)
    blocks, audit = paths(d, h)
    ref = references(d, h, y, dev, m, x)
    state = np.c_[x, views(np.load(DEST / "dense_local.npy", mmap_mode="r"))["recent"]]
    full = (h[:, -1, :, 5] > 0).all(1)
    quiet = gate(h[:n], np.load(DEST / "observed_local.npy", mmap_mode="r")[:n])
    w = weights(dev)
    rows = []
    for split in ("teams", "maps"):
        for group, usable in (("ten", full), ("reduced", ~full)):
            for task, t in (
                ("change", np.where(y < 3, y != 1, -1)),
                ("direction", np.where(np.isin(y, [0, 2]), y == 2, -1)),
                ("win", d.win.to_numpy()),
            ):
                scores = predict(d, state, blocks, usable, t, n, split)
                models = {"candidate": m["candidate"]["win"][:, 1]} if task == "win" else ref
                truth = t[:n] if task == "win" else np.eye(5)[y[:n]]
                for block, q in models.items():
                    old = ((q - truth) ** 2).reshape(n, -1).sum(1)
                    for key, delta in scores.items():
                        p = update(q, delta, task)
                        np.testing.assert_allclose(p[~usable[:n]], q[~usable[:n]], atol=1e-7)
                        new = ((p - truth) ** 2).reshape(n, -1).sum(1)
                        diff = old - new
                        by = pd.Series(w * diff).groupby(dev["map"].to_numpy()).sum()
                        rows.append(
                            dict(
                                split=split,
                                group=group,
                                task=task,
                                block=block,
                                recipe=key,
                                affected=usable[:n].sum(),
                                reference=w @ old,
                                brier=w @ new,
                                quiet=w @ (quiet * diff),
                                maps=(by > 0).sum(),
                                **interval(dev, w, diff),
                            )
                        )
                print(split, group, task, flush=True)
    table = pd.DataFrame(rows)
    print(table.round(7).to_string(index=False))
    table.to_csv(DEST / "anchorpath.csv", index=False)
    audit.to_csv(DEST / "anchorpath_audit.csv", index=False)


if __name__ == "__main__":
    main()
