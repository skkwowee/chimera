"""Factorial position and crouch probes for +16 survivors. Development only."""

from functools import partial
from pathlib import Path

import numpy as np
from gapfresh16 import rotate
from sight16 import TriangleMesh, clear, rtcore_scene
from worldkillwithdraw16 import main, select, trigger, wrap


def prepare(d, mid, log, old, new, delay, r, q, tick, *args):
    frame = d.iloc[r].reset_index(drop=True)
    return wrap(d, mid, log, old, new, delay, r, q, tick, *args, extension=partial(compare, frame, old, mid, new))


def compare(frame, old, mid, new, features, context, u, i, j, trade, changes, a, b):
    live = old[:, :, 5] > 0
    for x in (old, mid, new):
        assert ((x[:, :, 11][live] >= 0) & (x[:, :, 11][live] <= 1)).all()
    # Pose 0 is fixed. The remaining poses use observed horizontal displacement.
    poses = np.repeat(old[None], 5, axis=0)
    poses[1:, :, :, :2] = new[:, :, :2]
    poses[[2, 4], :, :, 2] = new[:, :, 2]
    poses[[3, 4], :, :, 11] = new[:, :, 11]
    head = poses[:, :, :, :3].copy()
    body = head.copy()
    head[:, :, :, 2] += 64 - 18 * poses[:, :, :, 11]
    body[:, :, :, 2] += 45 - 14 * poses[:, :, :, 11]
    grid = np.zeros((len(u), 5, 5), bool)
    for name, rows in frame.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        z = np.flatnonzero(np.isin(u, rows))
        for src in range(5):
            eye = head[src, u[z], i[z]]
            for dst in range(5):
                grid[z, src, dst] = clear(scene, eye, head[dst, u[z], j[z]]) | clear(scene, eye, body[dst, u[z], j[z]])
        del mesh, scene, tri
    np.testing.assert_array_equal(grid[:, 0, 0], a)
    np.testing.assert_array_equal(grid[:, 4, 4], b)

    def flags(src, dst):
        t, p, end = grid[:, 0, dst], grid[:, src, 0], grid[:, src, dst]
        return np.c_[a & ~t & p & ~end, ~a & ~t & p & end]

    np.testing.assert_array_equal(flags(4, 4), changes)
    xy, z, duck = [flags(k, k) for k in (1, 2, 3)]
    for k, name in enumerate(("closing", "opening")):
        actual = changes[:, k]
        missing = actual & ~xy[:, k]
        print(
            name,
            "observed, XY misses, recovered by Z only, duck only, either, requires both",
            actual.sum(),
            missing.sum(),
            *[
                sum(missing & m)
                for m in (z[:, k] & ~duck[:, k], duck[:, k] & ~z[:, k], z[:, k] & duck[:, k], ~z[:, k] & ~duck[:, k])
            ],
            flush=True,
        )
    delta = new[:, :, 11] - old[:, :, 11]
    killer = np.zeros_like(live)
    killer[u[trade], j[trade]] = True
    assert killer.sum() == len(old)
    for name, mask in [("all", live), ("killer", killer)]:
        print(
            name,
            "duck increase/decrease >=.25, elevation >=8",
            *[int((mask & x).sum()) for x in (delta >= 0.25, delta <= -0.25, abs(new[:, :, 2] - old[:, :, 2]) >= 8)],
            flush=True,
        )
    bank = {k: features[k] for k in ("refresh", "updated", "frozen", "reaction", "full", "wall", "change", "late")}
    wall = bank["wall"]
    for name, f in [("xy", xy), ("height", z), ("duck", duck), ("source", flags(4, 2)), ("target", flags(2, 4))]:
        bank[name] = np.c_[wall, f]
    base = bank["change"]
    peer = rotate(live)

    def pair(x):
        return np.c_[x[u, i], x[u, j]]

    current = pair(new[:, :, 11])
    prior = pair(old[:, :, 11])
    bank.update(
        stance=np.c_[base, current],
        prior=np.c_[base, prior],
        history=np.c_[base, prior, current],
        swapped=np.c_[base, prior, pair(new[np.arange(len(old))[:, None], peer, 11])],
        middle=np.c_[base, prior, pair(mid[:, :, 11])],
        killer=np.c_[base, prior, current * pair(killer)],
        other=np.c_[base, prior, current * pair(~killer)],
    )
    tests = (
        [("change", k) for k in ("xy", "height", "duck", "source", "target")]
        + [("height", "xy"), ("duck", "xy")]
        + [("history", k) for k in ("change", "prior", "stance", "swapped", "middle", "killer", "other")]
        + [("stance", "change"), ("prior", "change")]
    )
    values = [("history", "direct"), ("history", "change"), ("height", "direct"), ("stance", "direct")]
    return bank, context, tests, values


if __name__ == "__main__":
    main(
        partial(trigger, landmark=partial(select, extension=prepare, with_middle=True), output="worldkillstance16"),
        edges=True,
    )
