"""Xylia. Could two moving players see one another after a fresh hit?

At the Willowfin development impact clock, pair up to twelve reachable
centers per player. At most one per 60 degree sector in each of two
directed route bands (0..300, 300..575). Exclude endpoint moves under
40 units and starts over 180 units from the nearest nav center. A
stationary endpoint is always included. Try both head and chest from
each eye. Approximate a smoke obstruction on the eye-to-chest line.
Do not project future smoke expiration or changes of stance and gaze.
Heading uses the last 16 ticks. A clear route endpoint is a geometric
possibility, not a forecast of travel or proof of sight.

Columns per directed pair and band 0..5 cover solo movement against
a stationary target. Columns 6..11 cover moving both actors, grouped
by the longer route. Each group includes weighted coverage, largest
opening weight, aim, positive and negative movement weighting and
forward heading with aim. Joint motion uses both headings. Columns
12..15 count exclusively joint opportunities where neither endpoint
opens if the other player stays put, then joint forward weight in
short and longer range duels. The contact label is never read here.
"""

from pathlib import Path

import numpy as np
from history16 import OUT, development
from pairpaths16 import graph
from salalbank16 import FILE
from scipy.sparse.csgraph import dijkstra
from sight16 import TriangleMesh, clear, rtcore_scene
from startcover16 import clouds, obscured
from ulmusbank16 import REV, K, V

BANK = OUT / "xyliabank-local.npz"


def endpoints(tree, adj, loc):
    n = len(loc)
    dist, node = tree.query(loc)
    roots, inv = np.unique(node, return_inverse=True)
    cost = dijkstra(adj, indices=roots, limit=575).astype("f")
    centers = tree.data.astype("f")
    points = np.zeros((n, 13, 3), "f")
    price = np.full((n, 13), 999, "f")
    points[:, 0] = loc
    price[:, 0] = 0
    for start in range(0, n, 900):
        ids = np.arange(start, min(start + 900, n))
        route = cost[inv[ids]] + dist[ids, None].astype("f")
        row, to = np.where((route <= 575) & (dist[ids, None] <= 180))
        delta = centers[to] - loc[ids[row]]
        length = np.linalg.norm(delta, axis=1)
        keep = length >= 40
        row, to, delta, length = (a[keep] for a in (row, to, delta, length))
        sector = np.floor(np.arctan2(delta[:, 1], delta[:, 0]) * 3 / np.pi).astype(int) % 6
        far = route[row, to] > 300
        group = 6 * far + sector + 1
        code = 13 * row + group
        order = np.lexsort((to, abs(length - np.where(far, 380, 185)), code))
        pick = order[np.unique(code[order], return_index=True)[1]]
        locs = ids[row[pick]], group[pick]
        points[locs] = centers[to[pick]]
        price[locs] = route[row[pick], to[pick]]
    return points, price


def pairs(scene, cloud, r, src, dst, points, price, sight, forward, duck):
    n = len(r)
    m, i, j = np.where((price[src, :, None] < 999) & (price[dst, None, :] < 999))
    a, b = src[m], dst[m]
    length = np.maximum(price[a, i], price[b, j])
    time = (length > 300).astype(int)
    eye = points[a, i].copy()
    head = points[b, j].copy()
    eye[:, 2] += 64 - 18 * duck[a]
    head[:, 2] += 64 - 18 * duck[b]
    torso = head.copy()
    torso[:, 2] -= 19 - 4 * duck[b]
    other = eye.copy()
    other[:, 2] -= 19 - 4 * duck[a]
    clear_head = clear(scene, eye, head)

    def open_line(p, q):
        ok = clear_head | clear(scene, p, q)
        ix = np.flatnonzero(ok)
        ok[ix] &= ~obscured(cloud, r[m[ix]], p[ix], q[ix])
        return ok

    left = open_line(eye, torso)
    right = open_line(head, other)
    results = []
    for turn in range(2):
        if turn:
            i, j, a, b, eye, torso, left = j, i, b, a, head, other, right
        state = np.zeros((n, 13, 13), bool)
        state[m, i, j] = left
        alone = (i > 0) & (j == 0)
        joint = (i > 0) & (j > 0)
        opens = left & joint & ~state[m, i, 0] & ~state[m, 0, j]
        use = np.flatnonzero(left & (i > 0))
        delta = torso[use] - eye[use]
        length3 = np.linalg.norm(delta, axis=1).clip(1)
        cosine = np.einsum("ij,ij->i", delta, sight[a[use]]) / length3
        aim = np.exp(-np.degrees(np.arccos(cosine.clip(-1, 1))) / 16)
        weight = np.exp(-length[use] / 300)
        h = forward[a[use], i[use]]
        h += forward[b[use], j[use]]
        h /= 1 + joint[use].astype("f")
        fwd = weight * np.exp(h - 1)
        code = 2 * m + time
        out = np.zeros((2 * n, 16), "f")
        for col0, mode in [(0, alone), (6, joint)]:
            mask = mode[use]
            group = code[use[mask]]
            out[:, col0] = np.bincount(group, weights=weight[mask], minlength=2 * n) / np.bincount(
                code[mode], minlength=2 * n
            ).clip(1)
            for col, v in enumerate((weight, weight * aim, fwd, weight * np.exp(-h - 1), fwd * aim), col0 + 1):
                np.maximum.at(out[:, col], group, v[mask])
        for col, (mode, value) in enumerate(
            [
                (opens[use], weight),
                (opens[use], fwd),
                (joint[use] & (length3 <= 750), fwd),
                (joint[use] & (length3 > 750), fwd),
            ],
            12,
        ):
            np.maximum.at(out[:, col], code[use[mode]], value[mode])
        results.append(out.reshape(n, 2, 16))
    return results


def main():
    with np.load(FILE) as f:
        t = dict(f)
    d = development()[0].iloc[t["r"]].reset_index(drop=True)
    d["seconds"] = np.rint(t["context"][:, 1].astype(float) * 90 * 64) / 64
    cloud = clouds(d)
    x = t["pos"][:, :, 3]
    live = t["live"]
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
        delta = cur[:, :3] - t["pos"][row, slot, 1, :3]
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
    fields = dict(e=t["e"], r=t["r"], routes=out)
    if BANK.exists():
        with np.load(BANK) as f:
            for k, v in fields.items():
                np.testing.assert_array_equal(f[k], v)
    else:
        np.savez(BANK, **fields)


if __name__ == "__main__":
    main()
