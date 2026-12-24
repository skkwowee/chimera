"""Directed navigation distance to the planted bomb on first eligible wounds."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from crocoiteeuclaseaixsitewin16 import OUT, data, store, test
from pairpaths16 import graph
from scipy.sparse.csgraph import dijkstra


def routes(meta, a, i, pose, alive, base):
    pos = pose[:, -1, :, 2:5]
    bomb = a["bomb"][i]
    direct = np.linalg.norm(pos - bomb[:, None], axis=2)
    route = direct.copy()
    valid = np.zeros_like(alive)
    ref = json.loads((Path(__file__).resolve().parents[1] / "chimera13/geometry.json").read_text())
    for name, ix in meta.groupby("map").indices.items():
        path = Path.home() / ".awpy/navs" / f"de_{name}.json"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == ref[name]["sha256"]
        tree, adj = graph(path)
        err, source = tree.query(pos[ix])
        offset, dest = tree.query(bomb[ix])
        roots, idx = np.unique(dest, return_inverse=True)
        lengths = dijkstra(adj.T, indices=roots)[idx[:, None], source]
        valid[ix] = (err < 180) & (offset[:, None] < 180) & np.isfinite(lengths)
        route[ix] = np.where(valid[ix], np.maximum(lengths, direct[ix]), direct[ix])
    assert (route >= direct).all()
    print("live, mapped, detour>300", alive.sum(), (valid & alive).sum(), ((route > direct + 300) & alive).sum())
    rng = np.random.default_rng(815)
    fake = route.copy()
    for row, live in zip(fake, alive, strict=True):
        row[live] = rng.permutation(row[live])

    def pool(length):
        near = np.exp(-length / 600) * alive
        ct = near[:, 5:]
        ts = near[:, :5]
        return np.c_[ct.max(1), ts.max(1), ct.sum(1), ts.sum(1)]

    line = pool(direct)
    nav = pool(route)
    designs = dict(
        distance=np.c_[base, line],
        route=np.c_[base, nav],
        shuffle=np.c_[base, pool(fake)],
        both=np.c_[base, line, nav],
        ct=np.c_[base, nav[:, [0, 2]]],
        ctline=np.c_[base, line[:, [0, 2]]],
    )
    pairs = [
        ("route", "distance"),
        ("route", "tuned"),
        ("route", "shuffle"),
        ("both", "distance"),
        ("ct", "ctline"),
        ("ct", "tuned"),
        ("ct", "route"),
    ]
    return designs, pairs


if __name__ == "__main__":
    b, d, src, n, _ = data()
    rows, stats = [], []
    with np.load(store("land")) as a:
        for lag in (0, 16):
            test(a, b, d, src, n, lag, rows, stats, custom=routes)
    for name, values in [("routewin", rows), ("routewinstats", stats)]:
        pd.DataFrame(values).to_csv(OUT / ("crocoiteeuclaseaix" + name + ".csv"), index=False, float_format="%.10f")
