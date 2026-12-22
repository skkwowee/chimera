"""Schefferite. Reconstruct ten directed views at development misses.

One row per distinct pose time, then restore all readings and refresh
deaths at the actual query. Second view uses the latest earlier pose
8 through 24 ticks before the first pose in the same sampling window.
Use a static head or chest ray and the chest path smoke ellipsoid,
plus scope-adjusted camera and a binary flash proxy. No claim of
actual visibility. All comparisons are spectator diagnostics.
"""

from pathlib import Path

import numpy as np
from johannsenitenet16 import ROOT, development, e, k, m
from perception16 import frame
from scoroditevalue16 import SAME, TriangleMesh, clear, clouds, eye, obscured, rtcore_scene

FILE = ROOT / "schefferiterays-poses-local.npz"


def render(d, x, r, t):
    live = x[:, :, 5] > 0
    active = live[:, :, None] & live[:, None, :] & ~SAME
    meta = d.iloc[r].reset_index(drop=True)
    starts = np.zeros(len(x), int)
    for (s, match), ix in meta.groupby(["series", "demo"]).indices.items():
        with np.load(m.OUT / "smokecenters_local" / f"{s}_{match}.npz") as f:
            starts[ix] = f["rounds"][meta["round"].to_numpy()[ix] - 1, 0]
    assert (t >= starts).all()
    meta["seconds"] = (t - starts) / 64
    face = eye(x)
    body = x[:, :, :3].copy()
    body[:, :, 2] += 45 - 14 * x[:, :, 11]
    bank = clouds(meta)
    visible = np.zeros_like(active)
    fog = np.zeros_like(active)
    for name, idx in meta.groupby("map").indices.items():
        scene = rtcore_scene.EmbreeScene()
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        mesh = TriangleMesh(scene, tri)
        pos, a, b = np.where(active[idx])
        rows = idx[pos]
        p = face[rows, a]
        q = body[rows, b]
        visible[rows, a, b] = clear(scene, p, q) | clear(scene, p, face[rows, b])
        fog[rows, a, b] = obscured(bank, rows, p, q)
        del mesh, scene, tri
    camera = np.concatenate([frame(v, v[:, :, 10] > 0)[1] for v in np.array_split(x, 12)])
    return np.stack(
        [
            visible,
            visible & ~fog,
            camera & visible,
            camera & visible & ~fog,
            camera & visible & ~fog & (x[:, :, 14, None] <= 0),
        ],
        3,
    )


def main():
    d = development()[0]
    r, t, u, x, age, _, _, _, _ = e.readings()
    stamp = r * 10**7 + t
    with np.load(m.OUT / "refugegrid-local.npz") as f:
        key = f["r"] * 10**7 + f["tick"]
        a = np.searchsorted(key, stamp, side="right") - 1
        off = f["off"]
        b = np.searchsorted(off, stamp - age - key[a] - 8, side="right") - 1
        dt = stamp - age - key[a] - off[b]
        valid = (b >= 0) & (dt >= 8) & (dt <= 24)
        old = f["x"][a[valid], b[valid]]
    allkeys = np.r_[stamp - age, (stamp - age - dt)[valid]]
    keys, idx, inv = np.unique(allkeys, return_index=True, return_inverse=True)
    poses = np.concatenate([x, old])
    np.testing.assert_array_equal(poses, poses[idx][inv])
    print("poses", len(keys), valid.sum(), flush=True)
    layers = render(d, poses[idx], keys // 10**7, keys % 10**7)
    now = layers[inv[: len(r)]]
    past = np.zeros_like(now[:, :, :, 0])
    past[valid] = layers[inv[len(r) :], :, :, -1]
    dead = k.events()["dead"]
    probe = (r[:, None] * 100 + np.arange(10)) * 10**7 + t[:, None]
    j = np.searchsorted(dead, probe, side="right") - 1
    live = (x[:, :, 5] > 0) & ~((j >= 0) & (probe - dead[j.clip(0)] <= age[:, None]))
    still = live[:, :, None] & live[:, None, :]
    now &= still[:, :, :, None]
    past &= still
    print("directed lines", now.sum((0, 1, 2)), past.sum(), flush=True)
    ROOT.mkdir(exist_ok=True, parents=True)
    np.savez(FILE, r=r, t=t, u=u, age=age, now=now, past=past, valid=valid)


if __name__ == "__main__":
    main()
