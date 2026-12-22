"""Bustamite. Project every player's next lines from the last pose.

Development only. Use stride over 8 to 24 observed ticks, projected
16 and 32 ticks forward or backward with fixed stance and orientation.
Reject speeds over five units per tick and hold players when the head
or body would pass through the static mesh. Keep observed smoke fixed
at the miss, and refresh deaths. Emit geometry, smoke-adjusted line
and estimated camera separately. No actual perception assumed.
"""

from pathlib import Path

import numpy as np
from johannsenitenet16 import ROOT, development, e, k, m
from perception16 import frame
from scoroditevalue16 import SAME, TriangleMesh, clear, clouds, eye, obscured, rtcore_scene

FILE = ROOT / "bustamiterays-poses-local.npz"


def render(d, x, r, t, stride):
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
    result = np.zeros((*active.shape, 5, 3), bool)
    for name, idx in meta.groupby("map").indices.items():
        scene = rtcore_scene.EmbreeScene()
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        mesh = TriangleMesh(scene, tri)
        pos, a, b = np.where(active[idx])
        rows = idx[pos]
        for j, step in enumerate((0, 16, 32, -16, -32)):
            delta = step * stride
            if step:
                h, w = np.where((np.linalg.norm(delta[idx], axis=2) > 1) & live[idx])
                q = idx[h]
                good = clear(scene, face[q, w], face[q, w] + delta[q, w]) & clear(
                    scene, body[q, w], body[q, w] + delta[q, w]
                )
                delta[q[~good], w[~good]] = 0
            p = face[rows, a] + delta[rows, a]
            end = body[rows, b] + delta[rows, b]
            line = clear(scene, p, end) | clear(scene, p, face[rows, b] + delta[rows, b])
            loc = np.where(line)[0]
            seen = line.copy()
            seen[loc] &= ~obscured(bank, rows[loc], p[loc], end[loc])
            cur = x[idx].copy()
            cur[:, :, :3] += delta[idx]
            cam = frame(cur, cur[:, :, 10] > 0)[1][pos, a, b]
            result[rows, a, b, j] = np.stack([line, seen, cam], 1)
        print(name, len(idx), flush=True)
        del mesh, scene, tri
    return result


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
    stride = np.zeros_like(x[:, :, :3])
    stride[valid] = (x[valid, :, :3] - old[:, :, :3]) / dt[valid, None, None]
    stride[np.linalg.norm(stride, axis=2) > 5] = 0
    dead = k.events()["dead"]
    probe = (r[:, None] * 100 + np.arange(10)) * 10**7 + t[:, None]
    j = np.searchsorted(dead, probe, side="right") - 1
    live = (x[:, :, 5] > 0) & ~((j >= 0) & (probe - dead[j.clip(0)] <= age[:, None]))
    still = live[:, :, None] & live[:, None, :]
    x[:, :, 5] *= live
    rays = render(d, x, r, t, stride)
    assert not rays[~still].any()
    assert not (rays[..., 1] & ~rays[..., 0]).any()
    assert (rays[~valid] == rays[~valid, :, :, :1, :]).all()
    print("directed lines", rays.sum((0, 1, 2)), flush=True)
    ROOT.mkdir(exist_ok=True, parents=True)
    np.savez(FILE, r=r, t=t, u=u, age=age, rays=rays, pose=x, stride=stride, valid=valid)


if __name__ == "__main__":
    main()
