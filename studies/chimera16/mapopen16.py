"""Static exposure to hypothetical map positions. Only own position and movement are used."""

from pathlib import Path

import numpy as np
from forkangle16 import Angles
from history16 import OUT, development
from pairpaths16 import graph
from sight16 import clear


def probe(scene, tree, pose, delta, history=None, summarize=None):
    body = pose[:, :3].copy()
    body[:, 2] += 45 - 14 * pose[:, 11]
    step = delta.copy()
    step[:, 2] = 0
    step *= np.minimum(1, 125 / np.linalg.norm(step, axis=1).clip(min=1))[:, None]
    # Fixed draw per nearest nav node so the same hypothetical places are used across actions.
    _, root = tree.query(pose[:, :3])
    unique, inv = np.unique(root, return_inverse=True)
    choices = []
    for node in unique:
        ids = np.sort(tree.query_ball_point(tree.data[node], 1500))
        choices.append(np.random.default_rng(int(node)).choice(ids, 64, replace=len(ids) < 64))
    eyes = tree.data[np.stack(choices)[inv]] + [0, 0, 64]
    delta = eyes - body[:, None]
    keep = np.linalg.norm(delta, axis=2) > 100
    yaw = np.deg2rad(pose[:, 3])
    bearing = np.arctan2(delta[:, :, 1], delta[:, :, 0]) - yaw[:, None]
    behind = np.cos(bearing) < 0
    sector = np.floor((bearing % (2 * np.pi)) * 12 / (2 * np.pi)).astype(int) % 12

    def ray(end):
        return (
            clear(scene, eyes.reshape(-1, 3), np.broadcast_to(end[:, None], eyes.shape).reshape(-1, 3)).reshape(
                keep.shape
            )
            & keep
        )

    def stats(mask):
        bins = np.zeros((len(body), 12), bool)
        i, k = np.where(mask)
        bins[i, sector[i, k]] = True
        return np.c_[mask.sum(1), (mask & behind).sum(1), bins.sum(1)]

    now = ray(body)
    out = [np.c_[keep.sum(1), stats(now)]]
    if history is not None:
        previous = now
        for old in history:
            center = old[:, :3].copy()
            center[:, 2] += 45 - 14 * old[:, 11]
            seen = ray(center)
            if summarize is not None:
                return summarize(eyes,now,previous & ~seen)
            out.append(np.c_[stats(previous & ~seen), stats(seen & ~previous)])
            previous = seen
        return np.column_stack(out)
    for sign in (1, -1):
        end = body + sign * step
        moving = np.linalg.norm(step, axis=1) > 1
        moving[moving] = clear(scene, body[moving], end[moving])
        end[~moving] = body[~moving]
        future = ray(end)
        assert np.array_equal(future[~moving], now[~moving])
        out.append(np.c_[moving, stats(future & ~now), stats(now & ~future)])
    return np.column_stack(out)


def main():
    d, h, _, _ = development()
    r, j = np.where(h[:, -1, :, 5] > 0)
    result = np.full((len(r), 18), -1, np.int16)
    for name, ix in d.groupby("map").indices.items():
        tree, _ = graph(Path.home() / ".awpy/navs" / f"de_{name}.json")
        geo = Angles(name, tree)
        ids = np.flatnonzero(np.isin(r, ix))
        for start in range(0, len(ids), 4096):
            b = ids[start : start + 4096]
            x = h[r[b], -1, j[b]]
            result[b] = probe(geo.scene, tree, x, x[:, :3] - h[r[b], -2, j[b], :3])
        print(name, len(ids), flush=True)
        del geo
    assert (result >= 0).all() and result.max() <= 64
    np.savez(OUT / "mapopen-local.npz", r=r, j=j, x=result)
    print(len(r), result.mean(0))


if __name__ == "__main__":
    main()
