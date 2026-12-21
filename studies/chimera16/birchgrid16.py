"""Directed opportunities along wall-limited trajectories. Development only.

At each regular pause move each live player from the last observed pose,
using horizontal drift over 16 ticks capped at 250 units/s. Stop at the
first blocked eight-tick segment for eye or torso. Test every live
opposing pair in both directions at 8,16,32,64 ticks after the pause.
Project forward together, freeze shooter, freeze target, and reverse both.
At each moment compute map rays to head and torso, smoke clearance and
alignment to the current gaze. The shot-ready proxy combines current
load and item flags with estimated remaining impairment from past flash
reports and next attack clocks. No future activations or smoke removals
are read. This is spectator geometry, not a claim of visibility or
accurate trajectories, legal movement, attention or intent.
"""

from pathlib import Path

import numpy as np
from history16 import OUT, development
from islegrid16 import FILE, I, J
from reticleboard16 import clocks
from reticlepath16 import movement
from sight16 import TriangleMesh, clear, rtcore_scene
from startcover16 import clouds, obscured

CACHE = OUT / "birchgrid-local.npz"
WHEN = np.array([8, 16, 32, 64])


def scan(scene, bank, x, old, valid):
    v = (x[..., :3] - old[..., :3]) * 0.5
    v[..., 2] = 0
    v *= np.minimum(1, 31.25 / np.linalg.norm(v, axis=2, keepdims=True).clip(min=1))
    v *= ((x[..., 5] > 0) & (old[..., 5] > 0))[..., None]
    eye = x[..., :3].copy()
    body = eye.copy()
    eye[..., 2] += 64 - 18 * x[..., 11]
    body[..., 2] += 45 - 14 * x[..., 11]
    yaw, pitch = np.deg2rad(x[..., 3:5]).transpose(2, 0, 1)
    face = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], 2)
    row, edge = np.where(valid)
    src, dst = I[edge], J[edge]
    f = face[row, src]
    buf = np.zeros((*valid.shape, 4, 4, 3), np.uint8)

    def check(j, delta, k):
        start = eye[row, src] if k == 1 else eye[row, src] + delta[row, src]
        move = delta[row, dst] if k != 2 else 0
        head = eye[row, dst] + move
        mid = body[row, dst] + move
        high = clear(scene, start, head)
        low = clear(scene, start, mid)
        possible = np.flatnonzero(high | low)
        if not len(possible):
            return
        a = start[possible]
        panel = ~obscured(bank, row[possible], a, mid[possible])

        def align(end):
            vec = end[possible] - a
            dist = np.linalg.norm(vec, axis=1).clip(min=1)
            dot = (f[possible] * vec).sum(1)
            broad = np.exp(-np.arccos((dot / dist).clip(-1, 1)) * 5)
            tight = np.exp(-np.sqrt((dist**2 - dot**2).clip(min=0)) / 20) * (dot > 0)
            return np.maximum(broad, tight)

        angle = np.maximum(align(head) * high[possible], align(mid) * low[possible])
        buf[row[possible], edge[possible], k, j] = np.c_[np.ones(len(a)), panel, np.rint(angle * 255)].astype(np.uint8)

    for j, delta in enumerate(movement(scene, eye, body, v)):
        for k in range(3):
            check(j, delta, k)
    for j, delta in enumerate(movement(scene, eye, body, -v)):
        check(j, delta, 3)
    return buf


def main():
    d, h = development()[:2]
    with np.load(FILE) as f:
        r = f["r"]
        valid = f["valid"]
    x = h[r, -1]
    np.testing.assert_array_equal(valid, (x[:, I, 5] > 0) & (x[:, J, 5] > 0))
    old = np.load(OUT / "finepose-local.npy", mmap_mode="r")[r, -3]
    blind = np.load(OUT / "flashleft-local.npy", mmap_mode="r")[r, -1] * 64
    equip = np.load(OUT / "readystate-local.npy", mmap_mode="r")[r, -1]
    loaded = (equip[..., 0] >= 4) & (equip[..., 1] > 0) & (equip[..., 2] == 0) & (x[..., 5] > 0)
    with np.load(OUT / "reticleraw-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        wait = np.nan_to_num(clocks(f["x"][:, -1]))
    ready = loaded[..., None] & (np.maximum(blind, wait)[..., None] <= WHEN)
    bank = clouds(d.iloc[r].reset_index(drop=True))
    probe = np.zeros((*valid.shape, 4, 4, 3), np.uint8)
    for name, ix in d.iloc[r].groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        for start in range(0, len(ix), 1000):
            a = ix[start : start + 1000]
            probe[a] = scan(scene, bank[a], x[a], old[a], valid[a])
        del mesh, scene, tri
        print(name, len(ix), flush=True)
    assert not probe[~valid].any() and (probe[..., 1] <= probe[..., 0]).all()
    assert not ((~ready[..., 1:]) & ready[..., :-1]).any()
    print("Projected clear pair times", probe[..., 1].sum((0, 1)), flush=True)
    np.savez(CACHE, r=r, valid=valid, probe=probe, blind=blind, wait=wait, loaded=loaded, ready=ready)


if __name__ == "__main__":
    main()
