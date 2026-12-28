"""Could a currently blocked fight open after the kill?

Development only. Estimate horizontal velocity over the last quarter
second and attempt eight one-eighth-second steps. Reject and stop at
obstacles using eye and chest segments. Freeze the partner or move both.
Repeat for reversed and reassigned teammate velocities. The independent
strafe options estimate corner proximity even for stationary players.
These are geometric proxies, not legal routes or information a player has.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from gapreplytiming16 import timeline
from history16 import OUT, development, load_forecasts
from sight16 import TriangleMesh, clear, rtcore_scene


def paths(d, now, past, *, detailed=False, offsets=None):
    side = np.arange(10) // 5
    live = now[..., 5] > 0
    assert (past[..., 5][live] > 0).all()
    pair = live[:, :, None] & live[:, None, :] & (side[:, None] != side)
    e, a, b = np.where(pair)
    step = (now[..., :3] - past[..., :3]).copy() / 2
    step[..., 2] = 0
    step *= np.minimum(1, 31.25 / np.linalg.norm(step, axis=-1, keepdims=True).clip(min=1))
    step[~live] = 0
    other = step[np.arange(len(step))[:, None], rotate(live)]
    yaw = np.deg2rad(now[..., 3])
    left = 25 * np.stack([-np.sin(yaw), np.cos(yaw), np.zeros_like(yaw)], -1)
    directions = [step, -step, other, left, -left]
    if detailed:
        forward = 25 * np.stack([np.cos(yaw), np.sin(yaw), np.zeros_like(yaw)], -1)
        directions.extend([forward, -forward])
    options = np.stack(directions, axis=2)
    times = tuple(range(1, 9)) if detailed else (2, 4, 8)
    # Shot from i toward j when only i, only j, or both move.
    data = np.zeros((len(e), len(directions), len(times), 3), bool)
    for name, ix in d.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        idx = np.flatnonzero(np.isin(e, ix))
        u, v = a[idx], b[idx]
        frame = np.full(len(d), -1)
        frame[ix] = np.arange(len(ix))
        row = frame[e[idx]]
        assert (row >= 0).all()
        pos = now[ix, :, :3].copy()
        eye = pos.copy()
        eye[..., 2] += 64 - 18 * now[ix, :, 11]
        body = pos.copy()
        body[..., 2] += 45 - 14 * now[ix, :, 11]
        for j in range(len(directions)):
            stride = options[ix, :, j]
            move = live[ix] & (np.linalg.norm(stride, axis=-1) > 0)
            shift = np.zeros_like(stride)
            for tick in range(1, 9):
                for start in (eye, body):
                    if move.any():
                        p = (start + shift)[move]
                        move[move] = clear(scene, p, p + stride[move])
                shift[move] += stride[move]
                if tick not in times:
                    continue
                k = times.index(tick)
                if offsets is not None:
                    offsets[ix, :, j, k] = shift
                for s, (i1, i2) in enumerate(((True, False), (False, True), (True, True))):
                    src = eye[row, u] + shift[row, u] * i1
                    dst = shift[row, v] * i2
                    data[idx, j, k, s] = clear(scene, src, body[row, v] + dst) | clear(scene, src, eye[row, v] + dst)
        del mesh, scene, tri
        print(name, len(idx), flush=True)
    return e, a, b, data


def main():
    d, h, _, _ = development()
    t = timeline(h)
    n = len(load_forecasts()[0])
    with np.load(OUT / "gaplivecache-local.npz") as f:
        r = f["r"]
        np.testing.assert_array_equal(f["lags"][[-1, -4]], [0, 16])
        now, past = f["x"][:, [-1, -4]].transpose(1, 0, 2, 3)
    np.testing.assert_array_equal(r, np.flatnonzero(t["first_tick"] > 0))
    e, a, b, grid = paths(d.iloc[r].reset_index(drop=True), now, past)
    ids = e * 100 + a * 10 + b
    rev = np.searchsorted(ids, e * 100 + b * 10 + a)
    np.testing.assert_array_equal(rev[rev], np.arange(len(e)))
    with np.load(OUT / "gapliveview-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        wall = f["wall"][e, -1, a, b]
    blocked = ~(wall | wall[rev])
    lanes = (grid | grid[rev][:, :, :, [1, 0, 2]]) & blocked[:, None, None, None]
    np.savez_compressed(
        OUT / "gapcorner-local.npz", r=r, e=e, a=a, b=b, grid=grid, rev=rev, lanes=lanes, blocked=blocked
    )
    rows = []
    options = lanes.any((2, 3))
    play = options[:, 0]
    masks = dict(
        all=blocked,
        forward=play,
        reverse=options[:, 1],
        teammate=options[:, 2],
        forward_only=play & ~options[:, 1],
        reverse_only=options[:, 1] & ~play,
        side=options[:, 3:].any(1),
        still_blocked=blocked & ~options.any(1),
    )
    gap = t["second_tick"][r] - t["first_tick"][r]
    outcome = (t["second_killer"][r[e]] == a) & (t["second_victim"][r[e]] == b)
    np.testing.assert_array_equal(np.bincount(e, outcome, minlength=len(r)), t["reply"][r] > 0)
    killed = outcome | outcome[rev]
    for split, sub in dict(core=r[e] < n, extra=r[e] >= n).items():
        for group, z in masks.items():
            use = sub & z & (a < b)
            event = use & killed
            rows.append(
                dict(
                    split=split,
                    group=group,
                    pairs=use.sum(),
                    windows=np.unique(e[use]).size,
                    events=event.sum(),
                    rate=event.sum() / use.sum(),
                    late=(event & (gap[e] >= 32)).sum(),
                    second=(event & (gap[e] >= 64)).sum(),
                )
            )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "gapcorner.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
