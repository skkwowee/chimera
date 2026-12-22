"""Redbud. Does a teammate hold the opponent in each possible exchange?

Repeat the Quince path experiment at one and two seconds. For each
open eye-to-eye ray between the two moving players, ask whether a
stationary teammate on either side can cover that very position of
the opponent. Require a static ray without modeled smoke. For each
side store the chance of any ally line and any gun-ready line, best
alignment of a ready ally and best alignment of one at least sixty
degrees away as seen from the opponent. Average using both movers'
heading and speed. Measures include the probability of the two movers
meeting. Controls substitute a different helper's aim and readiness,
or those of the correct helper half a second earlier. Each substitution
leaves the current body and ray fixed.

Readiness uses equipment, loaded ammunition, reload and estimated flash
at the selected sample. A gun holder may still be unable to fire. Freeze
the current smoke ellipsoids. Assume no new utility. Use anonymous
listener flags from the preceding two seconds in 125ms bins, with
reported radius, 8Hz pose interpolation and friend-contaminated bins
removed. These inputs only estimate options and possible perception.
All rows are development preplant clocks with features through the pause.
"""

from pathlib import Path

import numpy as np
from history16 import OUT, development
from irokobank16 import BANK, K, V
from kauribank16 import REV
from pecancue16 import motion, start
from quincepath16 import weights
from sight16 import TriangleMesh, clear, rtcore_scene
from startcover16 import clouds, obscured
from tideview16 import pool, render

FILE = OUT / "redbudpath-local.npz"


def signals(d, h, r, live):
    raw = np.vstack(
        [np.load(OUT / "tideview_local" / f"{a}_{b}.npz")["rows"] for a, b in d.groupby(["series", "demo"]).indices]
    )
    assert (np.diff(r) > 0).all()
    keep = raw[np.isin(raw[:, 0], r)]
    assert (keep[:, 2] >= 0).all() and (keep[:, 2] < 128).all()
    all_steps, ally, _ = render(h, r, keep, np.zeros(len(keep), bool), True)
    flags = np.zeros((*live.shape, 4, 4), bool)
    flags[live] = pool(all_steps) & ~pool(ally)
    with np.load(OUT / "quinceview-audio-local.npz") as f:
        ids = np.searchsorted(r, f["r"])
        np.testing.assert_array_equal(r[ids], f["r"])
        np.testing.assert_array_equal(flags[ids], f["high"][0])
    return flags


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(min=1)


def helpers(scene, smoke, rows, caster, target, visible, who, eye, face, ready, live):
    # The four alternatives exclude the principal, even when cycling.
    group = 5 * (who // 5)[:, None] + (who[:, None] + np.arange(1, 5)) % 5
    sub = live[rows[:, None], group]
    origin = eye[rows[:, None], group]
    rays = np.zeros((len(rows), 7, 4), bool)
    i, a, j = np.where(visible.any(1)[..., None] & sub[:, None, :])
    src = origin[i, j]
    dst = target[i, a]
    ok = clear(scene, src, dst)
    ok[ok] &= ~obscured(smoke, rows[i[ok]], src[ok], dst[ok])
    rays[i, a, j] = ok
    slots = np.arange(4)
    move = np.where(sub[:, None, :], (slots - slots[:, None] - 1) % 4, 10).argmin(2)
    other = np.take_along_axis(group, move, axis=1)
    delta = unit(target[:, :, None] - origin[:, None, :])
    current = unit(target[:, None] - caster[:, :, None])
    wide = np.einsum("nijd,njkd->nijk", current, delta) <= 0.5
    mass = visible.sum(1)

    def total(a):
        return (a * mass).sum(1)

    pack = []
    for use, f in [(group, 0), (other, 0), (group, 1)]:
        arm = rays & ready[rows[:, None], use, f][:, None, :]
        aim = face[rows[:, None], use, f]
        dot = (delta * aim[:, None]).sum(-1).clip(-1, 1)
        w = arm * np.exp(38 * (dot - 1))
        pack.append(
            np.stack(
                [
                    total(rays.any(2)),
                    total(arm.any(2)),
                    total(w.max(2)),
                    ((wide * w[:, None]).max(3) * visible).sum((1, 2)),
                ],
                -1,
            )
        )
    return np.stack(pack)


def pair(scene, table, x, heading, speed, ii, jj, smoke, eye, face, ready, live):
    n = len(ii)
    ids, who = np.unique(np.r_[ii, jj], return_inverse=True)
    a, b = who[:n], who[n:]
    e, _, move = motion(scene, x[ids], heading[ids], speed[ids])
    p = weights(speed[ids])[1]
    wt = p[a, :, None] * p[b, None, :]
    board = np.zeros((3, n, 2, 8), "f")
    check = np.zeros((n, 2), "f")
    for k, dt in enumerate([1, 3]):
        points = e[:, None] + move[:, dt]
        src, dst = points[a], points[b]
        z = np.broadcast_arrays(src[:, :, None], dst[:, None, :])
        frm, to = [j.reshape(-1, 3) for j in z]
        opened = clear(scene, frm, to)
        rows = np.flatnonzero(opened)
        opened[rows] &= ~obscured(smoke, table[rows // 49], frm[rows], to[rows])
        prob = wt * opened.reshape(n, 7, 7)
        check[:, k] = prob.sum((1, 2))
        for j, own, foe, q, hero in [(0, src, dst, prob, ii), (4, dst, src, prob.transpose(0, 2, 1), jj)]:
            board[:, :, k, j : j + 4] = helpers(scene, smoke, table, own, foe, q, hero % 10, eye, face, ready, live)
    return board, check


def main():
    d, h = development()[:2]
    with np.load(BANK) as f:
        r, live = f["r"], f["live"]
    step = signals(d, h, r, live)
    print("anonymous step bins", step.sum((0, 1, 3)), flush=True)
    x = h[r, -1].copy()
    np.testing.assert_array_equal(x[..., 5] > 0, live)
    heading, speed = start(dict(x=x, r=r))
    eye = x[..., :3].copy()
    eye[..., 2] += 64 - 18 * x[..., 11]
    yaw, pitch = np.deg2rad(h[r, -2:, :, 3:5][:, ::-1]).transpose(3, 0, 2, 1)
    face = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], -1)
    weapon = np.load(OUT / "readystate-local.npy", mmap_mode="r")[r, -2:]
    with np.load(OUT / "pastview-local.npz") as f:
        blind = f["flash"][r, -2:] > 0
    ready = ((weapon[..., 0] >= 4) & (weapon[..., 1] > 0) & (weapon[..., 2] == 0) & ~blind)[:, ::-1].transpose(0, 2, 1)
    with np.load(OUT / "quincepath-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        use = f["near"]
        expected = f["heading"][..., [0, 8]]
    board = np.zeros((3, len(r), 50, 2, 8), "f")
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
            res, check = pair(
                scene,
                a,
                x.reshape(-1, x.shape[-1]),
                heading.ravel(),
                speed.ravel(),
                10 * a + V[j],
                10 * a + K[j],
                smoke,
                eye,
                face,
                ready,
                live,
            )
            np.testing.assert_allclose(check, expected[a, j], atol=2e-6)
            board[:, a, j] = res
            board[:, a, REV[j]] = res[..., [4, 5, 6, 7, 0, 1, 2, 3]]
        print(arena, len(e), flush=True)
        del mesh, scene, tri
    assert np.isfinite(board).all() and board.min() >= 0
    assert (board <= expected[None, ..., None] + 2.0e-6).all()
    print("open mass, held mass", expected.sum(), board[..., 2].sum((1, 2, 3)))
    fields = dict(
        r=r, step=step, **{k: p.reshape(len(r), 50, 16) for k, p in zip(("cover", "other", "lag"), board, strict=True)}
    )
    if FILE.exists():
        with np.load(FILE) as f:
            for name, value in fields.items():
                np.testing.assert_array_equal(value, f[name])
    else:
        np.savez(FILE, **fields)


if __name__ == "__main__":
    main()
