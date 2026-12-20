"""Score own aim relative to static map samples. No opponent coordinates."""

from pathlib import Path

import numpy as np
from forkangle16 import Angles
from history16 import OUT, development
from mapopen16 import probe
from pairpaths16 import graph
from social16 import peer_index


def summarize(pose, views, eyes, now, opened):
    origin = pose[:, :3].copy()
    origin[:, 2] += 64 - 18 * pose[:, 11]
    delta = eyes - origin[:, None]
    delta /= np.linalg.norm(delta, axis=2, keepdims=True).clip(min=1)
    result = [np.c_[now.sum(1), opened.sum(1)]]
    for v in views:
        yaw, pitch = np.deg2rad(v[:, 3:5]).T
        unit = np.c_[np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)]
        theta = np.rad2deg(np.arccos((delta * unit[:, None]).sum(2).clip(-1, 1)))
        score = np.exp(-theta / 10)
        for mask in (now, opened):
            result.append(
                np.c_[
                    (score * mask).max(1),
                    (score * mask).sum(1),
                    ((theta <= 15) & mask).sum(1),
                    ((theta > 50) & mask).sum(1),
                ]
            )
    return np.column_stack(result)


def main():
    d, h, _, _ = development()
    live = h[:, -1, :, 5] > 0
    r, j = np.where(live)
    peer = peer_index(live)[r, j]
    result = np.full((len(r), 26), -1, np.float32)
    for name, ix in d.groupby("map").indices.items():
        tree, _ = graph(Path.home() / ".awpy/navs" / f"de_{name}.json")
        geo = Angles(name, tree)
        ids = np.flatnonzero(np.isin(r, ix))
        for start in range(0, len(ids), 4096):
            b = ids[start : start + 4096]
            x = h[r[b], -1, j[b]]
            old = h[r[b], -2, j[b]]
            views = [x, old, h[r[b], -1, peer[b]]]

            def stats(eyes, now, opened, x=x, views=views):
                return summarize(x, views, eyes, now, opened)

            result[b] = probe(geo.scene, tree, x, np.zeros_like(x[:, :3]), [old], stats)
        print(name, flush=True)
        del geo
    assert (result >= 0).all() and result.max() <= 64
    old = np.load(OUT / "mappast-local.npz")
    np.testing.assert_array_equal(result[:, :2], old["x"][:, [1, 4]])
    np.testing.assert_allclose(result[peer == j, 2:10], result[peer == j, 18:])
    np.savez(OUT / "peekaim-local.npz", r=r, j=j, x=result[:, 2:])


if __name__ == "__main__":
    main()
