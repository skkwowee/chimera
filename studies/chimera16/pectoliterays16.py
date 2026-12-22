"""Pectolite. Project six age-corrected sightlines on all ten players.

Use only the last two eligible development poses before each miss.
Project to the miss and +4,+8,+16,+32,+64 ticks. Hold heading and
stance constant. Recompute alignment as relative positions change.
Freeze current smoke and reject head or chest paths through static
walls. This is not a measurement of perception or intent.
"""

from pathlib import Path

import numpy as np
from bustamiterays16 import FILE as PREV
from johannsenitenet16 import ROOT, development, k, m
from scoroditevalue16 import SAME, TriangleMesh, clear, clouds, eye, obscured, rtcore_scene

FILE = ROOT / "pectoliterays-path-local.npz"
HORIZONS = (0, 4, 8, 16, 32, 64)


def render(d, x, r, t, stride, age):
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
    result = np.zeros((*active.shape, 6, 3), np.uint8)
    _, heading = k.position(x[:, None], 0)
    for name, idx in meta.groupby("map").indices.items():
        scene = rtcore_scene.EmbreeScene()
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        mesh = TriangleMesh(scene, tri)
        pos, a, b = np.where(active[idx])
        rows = idx[pos]
        for j, step in enumerate(HORIZONS):
            delta = (age.astype("f")[:, None, None] + step) * stride
            if delta.any():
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
            vec = end - p
            cosine = (vec * heading[rows, a]).sum(1) / np.linalg.norm(vec, axis=1).clip(1)
            angle = np.degrees(np.arccos(cosine.clip(-1, 1)))
            align = np.rint(255 * np.exp(-angle / 12)).astype(np.uint8)
            result[rows, a, b, j] = np.stack([line, seen, align], 1)
        print(name, len(idx), flush=True)
        del mesh, scene, tri
    return result


def main():
    d = development()[0]
    with np.load(PREV) as f:
        r, t, u, x, age, stride, valid = (f[k] for k in ("r", "t", "u", "pose", "age", "stride", "valid"))
    live = x[:, :, 5] > 0
    still = live[:, :, None] & live[:, None, :]
    rays = render(d, x, r, t, stride, age)
    assert not rays[~still].any()
    assert (rays[..., 1] <= rays[..., 0]).all()
    assert (rays[~valid] == rays[~valid, :, :, :1, :]).all()
    print("directed lines", rays.sum((0, 1, 2)), flush=True)
    ROOT.mkdir(exist_ok=True, parents=True)
    np.savez(FILE, r=r, t=t, u=u, age=age, rays=rays, valid=valid)


if __name__ == "__main__":
    main()
