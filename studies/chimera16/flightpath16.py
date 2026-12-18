"""Approximate HE paths from prefix positions with point collisions against static triangles."""

from pathlib import Path

import numpy as np
from history16 import OUT, development
from sight16 import TriangleMesh, clear, rtcore_scene


def simulate(scene, tri, z, elasticity):
    left = 105 - z[:, 0]
    p = z[:, 1:4].copy()
    v = z[:, 4:7].copy()
    v[:, 2] -= 2.5
    count = np.zeros(len(p), int)
    for step in range(104):
        r = np.flatnonzero((left > step) & (count < 8))
        if not len(r):
            break
        move = v[r] / 64
        move[:, 2] -= 2.5 / 64
        v[r, 2] -= 5
        dist = scene.run(p[r], move, query="DISTANCE")
        ok = dist > 1
        p[r[ok]] += move[ok]
        k = r[~ok]
        if not len(k):
            continue
        ids = scene.run(p[k], move[~ok], query="INTERSECT")
        assert (ids >= 0).all()
        a, b, c = tri[ids].transpose(1, 0, 2)
        normal = np.cross(b - a, c - a)
        normal /= np.linalg.norm(normal, axis=1, keepdims=True).clip(min=1e-8)
        normal[(normal * move[~ok]).sum(1) > 0] *= -1
        p[k] += move[~ok] * dist[~ok, None] + normal * 0.5
        v[k] = (v[k] - 2 * (v[k] * normal).sum(1, keepdims=True) * normal) * elasticity
        count[k] += 1
        rest = (normal[:, 2] > 0.7) & (np.linalg.norm(v[k], axis=1) < 25)
        count[k[rest]] = 8
    return p


def main():
    d, h, _, _ = development()
    flight = np.load(OUT / "flight-local.npy")
    assert flight.shape == (len(d), 10, 7)
    result = np.zeros((len(d), 10, 4, 3), dtype="f")
    rays = np.zeros((len(d), 10, 10), bool)
    for name, ix in d.groupby("map").indices.items():
        r, i = np.where(flight[ix, :, 0] > 0)
        if not len(i):
            continue
        r = ix[r]
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        z = flight[r, i].astype("f")
        assert (z[:, 0] <= 104).all()
        time = (105 - z[:, 0]) / 64
        free = z[:, 1:4] + z[:, 4:] * time[:, None]
        free[:, 2] -= 160 * time * (time + 1 / 64)
        result[r, i, 0] = z[:, 1:4]
        result[r, i, 1] = free
        for k, e in enumerate([0.45, 0.25]):
            result[r, i, k + 2] = simulate(scene, tri, z, e)
        xyz = h[r, -1, :, :3].copy()
        xyz[:, :, 2] += 36
        start = np.repeat(result[r, i, 2], 10, axis=0)
        rays[r, i] = clear(scene, start, xyz.reshape(-1, 3)).reshape(-1, 10)
        del mesh, scene, tri
    assert np.isfinite(result).all()
    np.savez(OUT / "flightpath-local.npz", position=result, clear=rays)


if __name__ == "__main__":
    main()
