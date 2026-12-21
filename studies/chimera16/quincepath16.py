"""Quince. Joint reachability for preplant opposing pairs within 1,200 units.

From the pause compare staying with six arrested level paths for each
living player, using Pecan Cue's conservative collision and floor checks.
Test 49 pairs of end positions at one and two seconds. Static eye-to-eye
rays only. Approximate smoke by the current active ellipsoids. Store
both directions. Keep each player's aim fixed. The four estimates use
uniform move weights, recent heading weights, reversed heading weights
or uniform weights without smoke. All tests hold still probability fixed.
Features give open mass, best available ray, open mass moving either
alone or both, aim-weighted openings in each direction, and their product.
These are possible openings at estimated heights and speeds in a
simplified scene, not movement forecasts or verified perception.
Rebuild the derived bank in memory each run and verify prior output.
Development only.
"""

from pathlib import Path

import numpy as np
from history16 import OUT, development
from irokobank16 import BANK, K, V
from kauribank16 import REV
from pecancue16 import motion, start
from sight16 import TriangleMesh, clear, rtcore_scene
from startcover16 import clouds, obscured

FILE = OUT / "quincepath-local.npz"
KEYS = ("flat", "heading", "back", "unfiltered")


def weights(speed):
    v = np.minimum(1.0, speed / 220)
    still = 0.55 - 0.45 * v
    turn = np.cos(np.arange(6) * np.pi / 3)
    p = np.exp(np.array([0.0, 1.0, -1.0, 0.0])[:, None, None] * (0.25 + 2.5 * v[None, :, None]) * turn)
    return np.concatenate(
        [
            np.broadcast_to(still[None, :, None], (*p.shape[:2], 1)),
            p / p.sum(2, keepdims=True) * (1 - still)[None, :, None],
        ],
        2,
    ).astype("f")


def pair(scene, table, x, heading, speed, ii, jj, smoke):
    n = len(ii)
    ids, who = np.unique(np.r_[ii, jj], return_inverse=True)
    a, b = who[:n], who[n:]
    pose = x[ids]
    eye, _, move = motion(scene, pose, heading[ids], speed[ids])
    yaw, pitch = np.deg2rad(pose[:, 3:5]).T
    aim = np.c_[np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)]
    p = weights(speed[ids])
    wt = p[:, a, :, None] * p[:, b, None, :]
    board = np.zeros((4, n, 2, 8), "f")
    for k, dt in enumerate([1, 3]):
        points = eye[:, None] + move[:, dt]
        src = points[a]
        dst = points[b]
        z = np.broadcast_arrays(src[:, :, None], dst[:, None, :])
        frm, to = [j.reshape(-1, 3) for j in z]
        open_ray = clear(scene, frm, to)
        rows = np.flatnonzero(open_ray)
        ok = open_ray.copy()
        ok[rows] &= ~obscured(smoke, table[rows // 49], frm[rows], to[rows])
        q = wt * ok.reshape(n, 7, 7)
        q[3] = wt[3] * open_ray.reshape(n, 7, 7)
        line = dst[:, None, :] - src[:, :, None]
        unit = line / np.maximum(1, np.linalg.norm(line, axis=-1, keepdims=True))

        def aligned(direction, unit=unit):
            return np.exp(38 * ((unit * direction[:, None, None]).sum(-1).clip(-1, 1) - 1))

        left = aligned(aim[a])
        right = aligned(-aim[b])

        def total(v):
            return v.sum((2, 3))

        board[:, :, k] = np.stack(
            [
                total(q),
                q.any((2, 3)),
                q[:, :, 1:, 0].sum(2),
                q[:, :, 0, 1:].sum(2),
                total(q[:, :, 1:, 1:]),
                total(q * left),
                total(q * right),
                total(q * left * right),
            ],
            -1,
        )
    return board


def main():
    d, h = development()[:2]
    with np.load(BANK) as f:
        r, live = f["r"], f["live"]
    x = h[r, -1].copy()
    np.testing.assert_array_equal(x[..., 5] > 0, live)
    heading, speed = start(dict(x=x, r=r))
    dist = np.linalg.norm(x[:, V[:25], :3] - x[:, K[:25], :3], axis=-1)
    use = live[:, V[:25]] & live[:, K[:25]] & (dist <= 1200)
    board = np.zeros((4, len(r), 50, 2, 8), "f")
    frame = d.iloc[r].reset_index(drop=True)
    smoke = clouds(frame)
    for arena, idx in frame.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{arena}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        row, e = np.where(use[idx])
        row = idx[row]
        for off in range(0, len(e), 2400):
            i = slice(off, off + 2400)
            a = row[i]
            j = e[i]
            res = pair(
                scene,
                a,
                x.reshape(-1, x.shape[-1]),
                heading.ravel(),
                speed.ravel(),
                10 * a + V[j],
                10 * a + K[j],
                smoke,
            )
            board[:, a, j] = res
            board[:, a, REV[j]] = res[..., [0, 1, 3, 2, 4, 6, 5, 7]]
        print(arena, len(e), flush=True)
        del mesh, scene, tri
    assert np.isfinite(board).all() and board.max() < 1.00001 and board.min() >= 0
    assert np.all(board[0] <= board[3] + 1.0e-6)
    print(use.sum(), board[..., :1].sum((1, 2, 4)))
    fields = dict(r=r, near=use, **{k: p.reshape(len(r), 50, 16) for k, p in zip(KEYS, board, strict=True)})
    if FILE.exists():
        with np.load(FILE) as f:
            for name, value in fields.items():
                np.testing.assert_array_equal(value, f[name])
    else:
        np.savez(FILE, **fields)


if __name__ == "__main__":
    main()
