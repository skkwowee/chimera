"""Dahlia. Xylia's bilateral navigation opportunities at the kill.

Use active Camellia deaths in every round phase. Compute the full
graph in real T, CT order. Heading and stance use the current pose
and 16 ticks of history. The smoke snapshot ends at the kill.
"""

from pathlib import Path

import numpy as np
from camelliacue16 import OUT, read
from xyliabank16 import REV, K, TriangleMesh, V, clouds, endpoints, graph, pairs, rtcore_scene

BANK = OUT / "dahliabank-local.npz"


def main():
    t = read()
    d = t["frame"].copy()
    d["seconds"] = t["seconds"]
    cloud = clouds(d)
    x = t["x"][:, 1]
    live = (x[:, :, 5] > 0) & t["active"][:, None]
    valid = live[:, V] & live[:, K]
    out = np.zeros((len(d), 50, 2, 16), "f")
    root = Path.home() / ".awpy"
    for name, ix in d.groupby("map").indices.items():
        tri = np.fromfile(root / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        z, slot = np.where(live[ix])
        row = ix[z]
        idx = np.full(live.shape, -1)
        idx[row, slot] = np.arange(len(row))
        cur = x[row, slot]
        yaw, pitch = np.deg2rad(cur[:, 3]), np.deg2rad(cur[:, 4])
        sight = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], -1)
        delta = cur[:, :3] - t["x"][row, 0, slot, :3]
        delta[:, 2] = 0
        delta /= np.linalg.norm(delta, axis=1, keepdims=True).clip(min=62.5)
        points, price = endpoints(*graph(root / "navs" / f"de_{name}.json"), cur[:, :3])
        path = points - cur[:, None, :3]
        forward = (delta[:, None] * path).sum(-1) / np.linalg.norm(path, axis=2).clip(1)
        q, k = np.where(valid[ix, :25])
        for start in range(0, len(q), 3500):
            sel = slice(start, start + 3500)
            r = ix[q[sel]]
            p = k[sel]
            a, b = idx[r, V[p]], idx[r, K[p]]
            assert (a >= 0).all() and (b >= 0).all()
            out[r, p], out[r, REV[p]] = pairs(scene, cloud, r, a, b, points, price, sight, forward, cur[:, 11])
        print(name, len(q), round((price < 999).sum(1).mean(), 2), flush=True)
        del mesh, scene, tri
    assert np.isfinite(out).all() and out.min() >= 0 and out.max() <= 1.00001
    assert (out[..., 12] <= out[..., 7]).all() and not out[~valid].any()
    print("solo, both, exclusively joint", [(out[..., j] > 0).any(2).sum() for j in (1, 7, 12)])

    fields = dict(kills=t["kills"], routes=out)
    if BANK.exists():
        with np.load(BANK) as f:
            for k, v in fields.items():
                np.testing.assert_array_equal(f[k], v)
    else:
        np.savez(BANK, **fields)


if __name__ == "__main__":
    main()
