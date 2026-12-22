"""Rhodonite. What can each player do about an incoming sightline?

Probe both lateral and longitudinal directions relative to the
candidate's view, and continuing and reversing the last quarter second
of horizontal travel. Sample 32 and 96 units. Require a clear torso
and eye sweep, and a floor ray within a step at destination. Also probe
a stationary crouch. A shot lane from each rival to the candidate is
clear if a head or torso ray passes and the torso is outside the smoke
model's shadow. Freeze all opponents, stances and smoke. Ray tests are
opportunity proxies, not movement legality, intent or actual sight.

Store geometry through the read only. For separate labels, measure the
actual rays to both participants if still alive at +0.5 and +1.5 s
under the same frozen smoke. These outcome rays never enter forecasts.
Development only.
"""

from pathlib import Path

import numpy as np
from anatasebank16 import load, tracks
from lazulitescore16 import OUT, setup
from sight16 import TriangleMesh, clear, rtcore_scene
from startcover16 import clouds, obscured

FILE = OUT / "rhodonitecover-rays-local.npz"


def build():
    z, b, u, fr, _ = setup()
    n = len(u)
    r = z["r"][u]
    t = z["tick"][u]
    frame = fr.reset_index(drop=True).assign(seconds=z["time"][u])
    smoke = clouds(frame)
    e, _ = load()
    ix = {(k, c): i for i, (k, c) in enumerate(zip(e["r"], e["tick"], strict=True))}
    rows = [ix[k, c - 32] for k, c in zip(r, t, strict=True)]
    pose = tracks(e)[rows][:, [5, 7, 11, 19]]
    np.testing.assert_array_equal(pose[:, 1], z["pos"][u, 2][np.arange(n)[:, None], z["order"][u]])
    live = b["live"]
    active = b["possible"]
    room = np.zeros((n, 10, 14), bool)
    walls = np.zeros((n, 50, 16), bool)
    seen = np.zeros_like(walls)
    for m, ids in frame.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{m}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        h, edge = np.where(active[ids])
        a = edge // 5
        v = edge % 5 + 5 * (a < 5)
        g = ids[h]
        now = pose[ids, 1]
        key, j = np.where(live[ids])

        def points(x):
            body = x[..., :3].copy()
            eye = body.copy()
            body[..., 2] += 45 - 14 * x[..., 11]
            eye[..., 2] += 64 - 18 * x[..., 11]
            return body, eye

        body, eye = points(now)
        yaw = np.deg2rad(now[..., 3])
        face = np.stack([np.cos(yaw), np.sin(yaw), yaw * 0], -1)
        side = face[..., [1, 0, 2]].copy()
        side[..., 0] *= -1
        move = now[..., :3] - pose[ids, 0, :, :3]
        move[..., 2] = 0
        speed = np.linalg.norm(move, axis=2)
        move /= speed.clip(1)[..., None]

        def trace(k, start, end, head, scene=scene, g=g, edge=edge):
            open_ = clear(scene, start, end) | clear(scene, start, head)
            walls[g, edge, k] = open_
            seen[g, edge, k] = open_ & ~obscured(smoke, g, start, end)

        trace(0, eye[h, a], body[h, v], eye[h, v])
        room[ids, :, 0] = live[ids]
        for k, vec in enumerate((side, -side, face, -face, move, -move)):
            for l, d in enumerate((32, 96)):
                col = 1 + k * 2 + l
                delta = d * vec
                dest = now[key, j, :3] + delta[key, j]
                floor = ~clear(scene, dest + [0, 0, 18], dest - [0, 0, 22])
                ok = (
                    floor
                    & clear(scene, body[key, j], body[key, j] + delta[key, j])
                    & clear(scene, eye[key, j], eye[key, j] + delta[key, j])
                )
                if k >= 4:
                    ok &= speed[key, j] > 5
                room[ids[key], j, col] = ok
                trace(col, eye[h, a], body[h, v] + delta[h, v], eye[h, v] + delta[h, v])
        room[ids, :, 13] = live[ids] & (now[..., 11] < 0.5)
        dest = now[h, v, :3]
        trace(13, eye[h, a], dest + [0, 0, 31], dest + [0, 0, 46])
        for pt, col in [(2, 14), (3, 15)]:
            y = pose[ids, pt]
            torso, head = points(y)
            trace(col, head[h, a], torso[h, v], head[h, v])
            both = (y[h, a, 5] > 0) & (y[h, v, 5] > 0)
            walls[g, edge, col] &= both
            seen[g, edge, col] &= both
        del scene, mesh, tri
        print(m, len(ids), len(edge), flush=True)
    v = np.arange(50) % 5 + 5 * (np.arange(50) < 25)
    ok = room[:, v]
    assert np.all(seen <= walls)
    print(
        "current clear, rooms, can break",
        seen[..., 0].sum(),
        room.sum((0, 1)),
        (seen[..., :1] & ok & ~seen[..., :14]).any(-1).sum(),
    )
    return dict(u=u, room=room, active=active, seen=seen[active], walls=walls[active])


if __name__ == "__main__":
    np.savez_compressed(FILE, **build())
