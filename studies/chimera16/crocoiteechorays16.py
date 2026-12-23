"""Last enemy shot and step in two disjoint half-second windows.
Emitter and listener poses use the last cached tick at or before
the event. Smoke uses event time. Include sources who subsequently
died, but only listeners alive at the decision. All pairs are
spectator proxies. Demo events do not establish actual hearing.
"""

from pathlib import Path

import numpy as np
from crocoiteaidcover16 import TriangleMesh, clear, clouds, eye, obscured, rtcore_scene
from crocoiteaidnet16 import ROOT, development, k, keys, m, sample

FILE = ROOT / "crocoiteechorays-cue-local.npz"


def poses(z):
    with np.load(m.OUT / "refugegrid-local.npz") as f:
        key = keys(f["r"], f["tick"], f["i"], f["j"])
        order = np.argsort(key)
        want = keys(z["r"], z["tick"], z["i"], z["j"])
        q = order[np.searchsorted(key[order], want)]
        np.testing.assert_array_equal(key[q], want)
        return f["off"], f["x"][q]


def records(z):
    c = k.events()
    with np.load(m.OUT / "popfire-local.npz") as f:
        r, t, u, _, _, kind, _ = f["events"].T
    ok = (u >= 0) & (kind == 3)
    c["step"] = np.sort((100 * r[ok].astype(np.int64) + u[ok]) * 10**7 + t[ok])
    at = (100 * z["r"][:, None].astype(np.int64) + np.arange(10)) * 10**7 + z["t"][:, None]

    def last(name, delay):
        a = at - delay
        b = c[name]
        ix = np.searchsorted(b, a, "right") - 1
        lag = a - b[ix.clip(0)]
        return np.where((ix >= 0) & (lag < 32), lag, 99)

    return np.stack([last(n, h) for h in (0, 32) for n in ("shot", "step")], 1)


def main():
    z = sample()
    off, x = poses(z)
    lag = records(z)
    r, h, u = np.where(lag < 32)
    dt = 32 - 32 * (h // 2) - lag[r, h, u]
    ix = np.searchsorted(off, dt, "right") - 1
    gap = dt - off[ix]
    assert (gap >= 0).all()
    pose = x[r, ix]
    meta = development()[0].iloc[z["r"][r]].reset_index(drop=True)
    meta["seconds"] = (z["tick"][r] + dt - z["start"][r]) / 64
    sm = clouds(meta)
    eyes = eye(pose)
    idx = np.arange(len(pose))
    head = eyes[idx, u]
    body = pose[idx, u, :3].copy()
    body[:, 2] += 45 - 14 * pose[idx, u, 11]
    eligible = (
        (u[:, None] // 5 != np.arange(10) // 5) & z["live"][r] & (pose[:, :, 5] > 0) & (pose[idx, u, 5, None] > 0)
    )
    ray = np.zeros_like(eligible)
    smoke = np.zeros_like(eligible)
    for name, ids in meta.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        p, v = np.where(eligible[ids])
        b = ids[p]
        start = eyes[b, v]
        ray[b, v] = clear(scene, start, body[b]) | clear(scene, start, head[b])
        smoke[b, v] = obscured(sm, b, start, body[b])
        del mesh, scene, tri
    delta = body[:, None] - eyes
    yaw, pitch = np.deg2rad(pose[:, :, 3:5]).transpose(2, 0, 1)
    aim = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], 2)
    dist = np.linalg.norm(delta, axis=2)
    angle = np.arccos(((delta * aim).sum(2) / dist.clip(1)).clip(-1, 1))
    print(
        "events",
        len(r),
        "pairs",
        eligible.sum(),
        "current max pose lag",
        gap[h < 2].max(),
        "previous",
        gap[h >= 2].max(),
    )
    np.savez(
        FILE,
        **{key: z[key] for key in ("r", "t", "i", "j")},
        row=r,
        h=h,
        u=u,
        dt=dt,
        lag=lag[r, h, u],
        distance=dist,
        angle=angle,
        delta=delta,
        eligible=eligible,
        wall=~ray,
        smoke=smoke,
        flash=pose[:, :, 14] > 0,
    )


if __name__ == "__main__":
    main()
