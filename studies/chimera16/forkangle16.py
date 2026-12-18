"""Directed access to places with potential static sight of earlier objective areas."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from forkmix16 import inputs
from forkpath16 import regions
from forkreserve16 import evaluate
from history16 import OUT, load_forecasts
from scipy.sparse.csgraph import dijkstra
from sight16 import TriangleMesh, clear, rtcore_scene


class Angles:
    def __init__(self, name, tree):
        path = Path.home() / ".awpy/tris" / f"de_{name}.tri"
        ref = pd.read_csv(Path(__file__).parent / "development/sightmesh.csv").set_index("map")
        assert hashlib.sha256(path.read_bytes()).hexdigest() == ref.loc[name, "sha256"]
        self.scene = rtcore_scene.EmbreeScene()
        self.tri = np.fromfile(path, dtype="<f4").reshape(-1, 3, 3)
        self.mesh = TriangleMesh(self.scene, self.tri)
        self.tree = tree
        self.cache = {}

    def nodes(self, root):
        if root not in self.cache:
            xyz = self.tree.data
            ids = np.asarray(self.tree.query_ball_point(xyz[root], 1500))
            mask = clear(self.scene, xyz[ids] + [0, 0, 64], xyz[root] + [0, 0, 31])
            self.cache[root] = ids[mask]
        return self.cache[root]


def design(d, h):
    ix, x = inputs(d, h)
    n = len(load_forecasts()[0])
    zone = np.load(OUT / "zones-local.npy", mmap_mode="r").astype(bool)
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[:, -1, :5, 0]
    z = np.load(OUT / "forkpath-local.npz")["dist"][:, :, -1, :, 0]
    out = np.full((len(d), 2, 5, 2), np.nan)
    audit = []
    last = None
    for name, tree, adj, use, number, groups in regions(d, h, zone, inv):
        if name != last:
            angles = Angles(name, tree)
            last = name
            print(name, flush=True)
        assert (d["round"].to_numpy()[use] == number).all()
        xyz = h[use, -1, 5:, :3]
        err, node = tree.query(xyz)
        live = (h[use, -1, 5:, 5] > 0) & (use[:, None] < n)
        eyes = xyz.copy()
        eyes[:, :, 2] += 64 - 18 * h[use, -1, 5:, 11]
        for k, roots in enumerate(groups):
            visible = np.unique(np.concatenate([angles.nodes(i) for i in roots]))
            assert len(visible)
            radius = tree.__class__(tree.data[roots]).query(tree.data)[0]
            close = np.argsort(radius)[: len(visible)]
            for j, ids in enumerate([visible, close]):
                nav = dijkstra(adj.T, indices=ids, min_only=True)[node]
                ok = (err < 180) & np.isfinite(nav)
                out[use, k, :, j] = np.where(ok, nav, z[use, k, 5:])
                if j == 0:
                    same = live & ok & (nav == 0)
                    start = eyes[same]
                    actual = np.zeros(len(start), bool)
                    if len(start):
                        for root in roots:
                            end = tree.data[root] + [0, 0, 31]
                            actual |= clear(angles.scene, start, end) & (np.linalg.norm(start - end, axis=1) <= 1500)
                    audit.append(
                        dict(
                            map=name,
                            pairs=live.sum(),
                            fallback=(live & ~ok).sum(),
                            snapped=same.sum(),
                            verified=actual.sum(),
                        )
                    )
    pd.DataFrame(audit).groupby("map").sum().to_csv(OUT / "forkangleaudit.csv")
    np.testing.assert_array_equal(np.flatnonzero(np.isfinite(out).all((1, 2, 3))), ix)
    order = z[ix, :, inv[ix].argmax(1)].argsort(1)
    a = out[ix[:, None], order]
    live = h[ix, -1, 5:, 5] > 0
    base = x["both"]

    def features(v):
        p = np.exp(-v / 700) * live[:, None]
        return np.c_[base, p.sum(2), p.max(2)]

    return ix, dict(
        routes=base,
        angle=features(a[..., 0]),
        compact=features(a[..., 1]),
        snap=features(np.where(a[..., 0] == 0, 0, z[ix[:, None], order, 5:])),
    )


if __name__ == "__main__":
    evaluate(design, [("compact", "angle"), ("snap", "angle")], "forkangle.csv")
