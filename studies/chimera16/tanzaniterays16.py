"""Tanzanite. Project the next 1.5 seconds from the half-second read.

Advance both sides by the latest 16-tick displacement, capped at 250
units/s, holding gaze, height and smoke fixed. When the torso path is
blocked keep the last valid point. Evaluate visibility and alignment at
seven times. Reversing velocity is a refitted diagnostic. Replays only.
Targets identify the first opponent hurt by each side's first shooter.
If hitting two simultaneously share the target equally, so summing over
opponents gives exactly the prior shooter outcome. No damage labels
enter features.
"""

from pathlib import Path

import numpy as np
from sight16 import TriangleMesh, clear, rtcore_scene
from startcover16 import clouds, obscured
from tanzanitescore16 import OUT, data

RAYS = OUT / "tanzaniterays-strict-sample-local.npz"
TIMES = (0, 8, 16, 24, 32, 48, 64, 96)


def project(z):
    now = z["pos"][:, :, :, 3].reshape(-1, 10, 15)
    earlier = z["pos"][:, :, :, 2].reshape(-1, 10, 15)
    frame = z["frame"].assign(seconds=z["seconds"])
    bank = clouds(frame)
    pair = np.arange(50)
    i = pair // 5
    j = (1 - i // 5) * 5 + pair % 5
    output = np.zeros((len(now), 2, 50, len(TIMES), 3), "f")
    for arena, rows in frame.groupby("map").indices.items():
        vertices = np.fromfile(Path.home() / ".awpy/tris" / f"de_{arena}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, vertices)
        x = now[rows]
        unit = x[..., :3].copy()
        unit[:, :, 2] += 45 - 14 * x[:, :, 11]
        yaw, pitch = np.deg2rad(x[..., 3:5]).transpose(2, 0, 1)
        face = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], -1)
        velocity = x[..., :2] - earlier[rows, :, :2]
        velocity *= np.minimum(1, 62.5 / np.linalg.norm(velocity, axis=2).clip(1))[..., None]
        for h, sign in enumerate([1, -1]):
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
                start = eye[:, i].reshape(-1, 3)
                head = eye[:, j].reshape(-1, 3)
                end = body[:, j].reshape(-1, 3)
                light = clear(scene, start, head) | clear(scene, start, end)
                smoke = obscured(bank, np.repeat(rows, 50), start, end)
                diff = end - start
                cosine = (diff * face[:, i].reshape(-1, 3)).sum(1) / np.linalg.norm(diff, axis=1).clip(1)
                focus = np.exp(-np.rad2deg(np.arccos(cosine.clip(-1, 1))) / 18)
                output[rows, h, :, k] = np.stack([light, smoke, focus], 1).reshape(len(rows), 50, 3)
        del scene, mesh, vertices
    assert np.array_equal(output[:, 0, :, 0], output[:, 1, :, 0])
    vis = (output[:, 0, :, 0, 0] > 0) & (output[:, 0, :, 0, 1] == 0)
    np.testing.assert_array_equal(vis[:, :25].reshape(-1, 5, 5), z["current"][..., 0])
    return output.reshape(len(now), 2, 2, 5, 5, len(TIMES), 3).astype("f2")


def targets(z):
    order = z["order"]
    with np.load(OUT / "popfire-targets-local.npz") as f:
        matches = np.flatnonzero(np.isin(f["r"] * 10**7 + f["tick"], z["r"] * 10**7 + z["tick"]))
        np.testing.assert_array_equal(z["tick"], f["tick"][matches])
        np.testing.assert_array_equal(z["r"], f["r"][matches])
        when = f["when"][matches]
    duel = when[np.arange(len(order))[:, None, None, None], order[..., None], order[:, ::-1, None, :]]
    np.testing.assert_array_equal(duel.min(3), z["dealt"])
    share = (duel == z["dealt"][..., None]) & z["label"][..., 1, None]
    weights = share / share.sum(3, keepdims=True).clip(1)
    print("Multiple victims", int((share.sum(3) > 1).sum()), flush=True)
    return weights.astype("f")


if __name__ == "__main__":
    z = data()
    np.savez(RAYS, r=z["r"], tick=z["tick"], weights=targets(z), rays=project(z))
