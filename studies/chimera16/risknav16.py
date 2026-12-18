"""Freeze T sight at cutoff and charge extra for crossing exposed navigation areas."""

import hashlib
import json
from pathlib import Path

import numpy as np
from history16 import DEST, OUT, development
from pairpaths16 import graph
from scipy.sparse.csgraph import dijkstra
from sight16 import TriangleMesh, clear, rtcore_scene
from smokerays16 import crosses


def centers(d, x):
    result = [[] for _ in range(len(d))]
    for (series, demo), rows in d.groupby(["series", "demo"]).indices.items():
        z = dict(np.load(OUT / "smokecenters_local" / f"{series}_{demo}.npz"))
        for k, ids in d.iloc[rows].groupby("round").indices.items():
            start, stop = z["rounds"][k - 1]
            events = sorted(
                (t, kind, key, xyz) for kind in ("start", "end") for t, key, *xyz in z[kind] if start <= t <= stop
            )
            for r in rows[ids]:
                now = start + d.seconds.iloc[r] * 64
                active = {}
                for t, kind, key, xyz in events:
                    if t > now:
                        break
                    if kind == "start" and now - t < 23 * 64:
                        active[key] = xyz
                    else:
                        active.pop(key, None)
                result[r] = list(active.values())
    return result


def masks(scene, x, nodes, scope, smoke):
    eye = x[:, :3].copy()
    eye[:, 2] += 64 - 18 * x[:, 11]
    body = nodes + [0, 0, 45]
    delta = body[None] - eye[:, None]
    a, b = np.indices(delta.shape[:2]).reshape(2, -1)
    ray = clear(scene, eye[a], body[b]).reshape(delta.shape[:2])
    blocked = np.zeros_like(ray)
    for pos in smoke:
        offset = (np.array(pos) + [0, 0, 60] - eye[:, None]) / [144, 144, 100]
        v = delta / [144, 144, 100]
        t = ((offset * v).sum(-1) / (v * v).sum(-1).clip(min=1e-12)).clip(0, 1)
        blocked |= ((offset - t[..., None] * v) ** 2).sum(-1) <= 1

    def view(offset):
        y, p = np.deg2rad(x[:, 3:5]).T
        c, s = np.cos(y + offset), np.sin(y + offset)
        f = np.stack([c * np.cos(p), s * np.cos(p), -np.sin(p)], 1)
        side = np.stack([-s, c, np.zeros_like(c)], 1)

        def dot(v):
            return (delta * v[:, None]).sum(-1)

        fw = dot(f)
        return (abs(dot(side)) < fw * np.where(scope[:, None], 0.45, 4 / 3)) & (
            abs(dot(np.cross(f, side))) < fw * np.where(scope[:, None], 0.3, 0.75)
        )

    return ray, ray & ~blocked & view(0), ray & ~blocked & view(np.pi / 2)


def main():
    d, h, _, _ = development()
    route = np.load(OUT / "approachray-local.npz")
    ix = route["ix"]
    df = d.iloc[ix].reset_index(drop=True)
    x = h[ix, -1]
    smoke = centers(df, x)
    sm = np.stack([crosses(p, s) if s else np.zeros((10, 10), bool) for p, s in zip(x, smoke, strict=True)])
    view = np.load(OUT / "pastview-local.npz")
    np.testing.assert_array_equal(sm, view["smoke"][ix, -1] > 0)
    flash = view["flash"][ix, -1, :5] > 0
    known = view["possible"][ix, -5:, 5:, :5].any((1, 2))
    scope = np.load(DEST / "observed_local.npy", mmap_mode="r")[ix, -1, :5, 2] > 0
    goal = np.load(DEST / "clock_local.npy")[ix, 1:]
    hashes = json.loads((Path(__file__).resolve().parents[1] / "chimera13/geometry.json").read_text())
    cost = np.zeros((len(ix), 5, 6), dtype=float)
    for name, rows in df.groupby("map").indices.items():
        path = Path.home() / ".awpy/navs" / f"de_{name}.json"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == hashes[name]["sha256"]
        tree, adj = graph(path)
        rev = adj.T.tocsr()
        src = np.repeat(np.arange(tree.n), np.diff(rev.indptr))
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        for r in rows:
            live = x[r, :5, 5] > 0
            ct = route["trusted"][r]
            if not ct.any():
                continue
            ray, actual, rot = masks(scene, x[r, :5][live], tree.data, scope[r, live], smoke[r])
            actual &= ~flash[r, live, None]
            rot &= ~flash[r, live, None]
            start = tree.query(x[r, 5:, :3][ct])[1]
            end = tree.query(goal[r])[1]
            raw, pred = dijkstra(rev, indices=end, return_predecessors=True)
            for j, zone in enumerate(
                [ray.any(0), actual.any(0), rot.any(0), actual[known[r, live]].any(0), actual[~known[r, live]].any(0)]
            ):
                a = rev.copy()
                a.data *= 1 + 0.5 * zone[src] + 0.5 * zone[rev.indices]
                risk = dijkstra(a, indices=end)[start]
                cost[r, ct, j] = risk - raw[start]
                if j == 1:
                    for c, node in zip(np.flatnonzero(ct), start, strict=True):
                        while node != end:
                            nxt = pred[node]
                            assert nxt >= 0
                            cost[r, c, 5] += np.linalg.norm(tree.data[node] - tree.data[nxt]) * (
                                0.5 * zone[node] + 0.5 * zone[nxt]
                            )
                            node = nxt
        del mesh, scene, tri
        print(name, flush=True)
    assert np.isfinite(cost).all() and cost.min() > -1e-5
    assert (cost[:, :, 1] <= cost[:, :, 5] + 1e-4).all()
    np.savez(OUT / "risknav-local.npz", ix=ix, cost=cost)


if __name__ == "__main__":
    main()
