"""Benitoite. Project every live opposing pair at each read.

Apply the previous quarter second of horizontal motion, capped at 250
units per second. Stop each player at the last unobstructed sample on a
blocked torso path. Hold angles and smoke fixed. Trace both ways. Only
positions through the read are used. Development spectator geometry.
"""

from pathlib import Path

import numpy as np
from anatasebank16 import BANK, OUT
from history16 import development
from sight16 import TriangleMesh, clear, rtcore_scene
from startcover16 import clouds, obscured

RAYS = OUT / "benitoiterays-dev-local.npz"
TIMES = (0, 16, 32, 48, 64, 96)


def project(z):
    now = z["pos"][:, 2]
    earlier = z["pos"][:, 1]
    frame = development()[0].iloc[z["r"]].reset_index(drop=True).assign(seconds=z["time"])
    bank = clouds(frame)
    output = np.zeros((len(now), 1, 50, len(TIMES), 3), "f")
    for arena, rows in frame.groupby("map").indices.items():
        vertices = np.fromfile(Path.home() / ".awpy/tris" / f"de_{arena}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, vertices)
        x = now[rows]
        r = np.arange(len(rows))[:, None]
        v = np.broadcast_to(np.repeat(np.arange(5), 5), (len(rows), 25))
        w = np.broadcast_to(np.tile(np.arange(5, 10), 5), v.shape)
        i, j = np.c_[v, w], np.c_[w, v]
        valid = (x[r, i, 5] > 0) & (x[r, j, 5] > 0)
        unit = x[..., :3].copy()
        unit[:, :, 2] += 45 - 14 * x[:, :, 11]
        yaw, pitch = np.deg2rad(x[..., 3:5]).transpose(2, 0, 1)
        face = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], -1)
        velocity = x[..., :2] - earlier[rows, :, :2]
        velocity *= np.minimum(1, 62.5 / np.linalg.norm(velocity, axis=2).clip(1))[..., None]
        for h, sign in enumerate([1]):
            body = unit.copy()
            free = np.ones(unit.shape[:2], bool)
            for k, tick in enumerate(TIMES):
                if tick:
                    trial = unit.copy()
                    trial[..., :2] += sign * velocity * tick / 16
                    free &= clear(scene, body.reshape(-1, 3), trial.reshape(-1, 3)).reshape(free.shape)
                    body[free] = trial[free]
                eye = body.copy()
                eye[..., 2] += 19 - 4 * x[..., 11]
                start = eye[r, i].reshape(-1, 3)
                head = eye[r, j].reshape(-1, 3)
                end = body[r, j].reshape(-1, 3)
                light = clear(scene, start, head) | clear(scene, start, end)
                smoke = obscured(bank, np.repeat(rows, 50), start, end)
                diff = end - start
                cosine = (diff * face[r, i].reshape(-1, 3)).sum(1) / np.linalg.norm(diff, axis=1).clip(1)
                focus = np.exp(-np.rad2deg(np.arccos(cosine.clip(-1, 1))) / 18)
                output[rows, h, :, k] = np.stack([light, smoke, focus], 1).reshape(len(rows), 50, 3) * valid[..., None]
        del scene, mesh, vertices
    a = output.reshape(len(now), 2, 5, 5, len(TIMES), 3).astype("f2")
    from anataserays16 import RAYS as OLD

    with np.load(OLD) as f:
        tmp = a[np.arange(len(now))[:, None], :, z["i"] % 5].swapaxes(1, 2)
        np.testing.assert_array_equal(f["rays"][:, 0], tmp)
    return a


if __name__ == "__main__":
    with np.load(BANK) as f:
        z = dict(f)
    a = project(z)
    assert np.isfinite(a).all()
    print(a.shape, a[..., 0].mean(dtype=float), flush=True)
    np.savez(RAYS, tick=z["tick"], r=z["r"], rays=a)
