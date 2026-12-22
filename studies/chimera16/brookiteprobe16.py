"""Brookite. Probe whether a small change of path could open an angle.

Sample at 24, 56 and 96 ticks. Keep the current camera, smoke and
altitude. Check a short stride to either side relative to the player’s
own gaze, for one player at a time with everyone else stationary.
Compare to each player independently stopping while the other continues
and to a lateral stride while carrying some forward momentum. Cap speed
at 250 units/s. Reject a blocked torso path. This measures geometric
opportunity, not pathfinding or a prediction of which step was taken.
Only through-read geometry. Development only.
"""

from pathlib import Path

import numpy as np
from anatasebank16 import BANK, OUT
from history16 import development
from sight16 import TriangleMesh, clear, rtcore_scene
from startcover16 import clouds, obscured

PROBE = OUT / "brookiteprobe-features-local.npz"
TIMES = (24, 56, 96)


def build(z):
    now = z["pos"][:, 2]
    old = z["pos"][:, 1]
    frame = development()[0].iloc[z["r"]].reset_index(drop=True).assign(seconds=z["time"])
    bank = clouds(frame)
    out = np.zeros((len(now), 10, 3, 3, 2, 3), "f2")
    for arena, rows in frame.groupby("map").indices.items():
        vertices = np.fromfile(Path.home() / ".awpy/tris" / f"de_{arena}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, vertices)
        x = now[rows]
        r = np.arange(len(rows))[:, None]
        i = np.repeat(z["i"][rows] % 5, 5, 1)
        j = np.broadcast_to(np.tile(np.arange(5, 10), 2), i.shape)
        valid = (x[r, i, 5] > 0) & (x[r, j, 5] > 0)
        unit = x[..., :3].copy()
        unit[:, :, 2] += 45 - 14 * x[:, :, 11]
        yaw, pitch = np.deg2rad(x[..., 3:5]).transpose(2, 0, 1)
        face = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], -1)
        side = np.stack([-np.sin(yaw), np.cos(yaw)], -1)
        pace = x[..., :2] - old[rows, :, :2]

        def limit(v):
            return v * np.minimum(1, 62.5 / np.linalg.norm(v, axis=-1).clip(1))[..., None]

        speed = limit(pace)
        for h, tick in enumerate(TIMES):
            drift = speed * tick / 16
            step = side * (tick / 16) ** 0.7 * 26
            for kind, (start, delta) in enumerate([(0, step), (drift, 0), (0.65 * drift, step)]):
                for actor in range(2):
                    samples = []
                    for sign in [1] if kind == 1 else [-1, 1]:
                        movement = limit((start + sign * delta) * 16 / tick) * tick / 16
                        body = unit.copy()
                        body[..., :2] += movement
                        good = clear(scene, unit.reshape(-1, 3), body.reshape(-1, 3)).reshape(len(rows), 10)
                        body[~good] = unit[~good]
                        src = (body if actor == 0 else unit)[r, i].copy()
                        dst = (body if actor == 1 else unit)[r, j]
                        src[..., 2] += 19 - 4 * x[r, i, 11]
                        head = dst.copy()
                        head[..., 2] += 19 - 4 * x[r, j, 11]
                        a = src.reshape(-1, 3)
                        b = dst.reshape(-1, 3)
                        light = clear(scene, a, head.reshape(-1, 3)) | clear(scene, a, b)
                        show = light & ~obscured(bank, np.repeat(rows, 10), a, b)
                        diff = dst - src
                        dot = (diff * face[r, i]).sum(2) / np.linalg.norm(diff, axis=2).clip(1)
                        angle = np.rad2deg(np.arccos(dot.clip(-1, 1)))
                        on = show.reshape(i.shape) & valid
                        samples.append(np.stack([on, on * np.exp(-angle / 22), on * (angle < 45)], 2))
                    out[rows, :, h, kind, actor] = np.mean(samples, axis=0)
        del scene, mesh, vertices
    assert np.isfinite(out).all()
    return out.reshape(len(now), 2, 5, 3, 3, 2, 3)


if __name__ == "__main__":
    with np.load(BANK) as f:
        z = dict(f)
    a = build(z)
    print(a.shape, a.mean(dtype=float), flush=True)
    np.savez(PROBE, r=z["r"], tick=z["tick"], probe=a)
