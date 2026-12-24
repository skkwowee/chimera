"""Pair-only static LOS and smoke at every tick. Preserve impact-tick coordinates."""

from pathlib import Path

import numpy as np
from crocoiteeuclaseflintpose16 import data, read, store, vane
from crocoiteeuclasevanesector16 import OUT
from sight16 import TriangleMesh, clear, rtcore_scene


def smoke(meta, ticks, eye, torso):
    out = np.zeros_like(ticks, bool)
    size = np.array([144, 144, 100])
    for (series, demo), ix in meta.groupby(["series", "demo"]).indices.items():
        with np.load(OUT / "smokecenters_local" / f"{series}_{demo}.npz") as z:
            start, end = z["start"], z["end"]
            bounds = z["rounds"]
        for rnd, rows in meta.iloc[ix].groupby("round").indices.items():
            pos = ix[rows]
            lo, hi = bounds[rnd - 1]
            for t, key, x, y, z in start[(start[:, 0] >= lo) & (start[:, 0] <= hi)]:
                stop = end[(end[:, 1] == key) & (end[:, 0] >= t), 0].min(initial=t + 23 * 64)
                again = start[(start[:, 1] == key) & (start[:, 0] > t), 0].min(initial=t + 23 * 64)
                u, v = np.where((ticks[pos] >= t) & (ticks[pos] < min(stop, again)))
                if not len(u):
                    continue
                row = pos[u]
                origin = eye[row, v].astype(float)
                ray = (torso[row, v] - origin) / size
                offset = ([x, y, z + 60] - origin) / size
                dist = ((offset * ray).sum(1) / (ray**2).sum(1).clip(1e-12)).clip(0, 1)
                out[row, v] |= ((offset - ray * dist[:, None]) ** 2).sum(1) <= 1
    return out


def main():
    b, d, src, n, f, a, count, route = data()
    s = read("pose", store)
    i, j, h = s["i"], s["j"], s["h"]
    meta = d.iloc[s["r"]].reset_index(drop=True)
    p = s["pose"]
    live = (p[:, :, :, 0] > 0).all(2)
    eligible = s["valid"] & np.c_[live[:, 0], live[:, :-1]]
    ticks = s["tick"][:, None] + np.arange(129)
    eye = p[:, :, :, 2:5].copy()
    eye[:, :, :, 2] += 64 - 18 * p[:, :, :, 7]
    body = p[:, :, :, 2:5].copy()
    body[:, :, :, 2] += 45 - 14 * p[:, :, :, 7]
    wall = np.zeros_like(p[:, :, :, 0], bool)
    for name, rows in meta.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        u, v = np.where(eligible[rows])
        row = rows[u]
        for k in range(2):
            origin = eye[row, v, k]
            wall[row, v, k] = clear(scene, origin, eye[row, v, 1 - k]) | clear(scene, origin, body[row, v, 1 - k])
        del mesh, scene, tri
    screen = np.stack([smoke(meta, ticks, eye[:, :, k], body[:, :, 1 - k]) for k in range(2)], 2)
    yaw = np.deg2rad(p[:, :, :, 5])
    pitch = np.deg2rad(p[:, :, :, 6])
    facing = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], 3)
    delta = body[:, :, ::-1] - eye
    angle = np.rad2deg(np.arccos(((facing * delta).sum(3) / np.linalg.norm(delta, axis=3).clip(1)).clip(-1, 1)))
    los = wall & ~screen
    ready = los & ~s["flash"] & (angle <= 15)
    for tag, steps in [("reveal", [16, 32, 48, 64]), ("mid", [8, 24, 40, 56])]:
        ref = read(tag, vane)
        for t in steps:
            for z, mask in [("clear", los), ("ready", ready)]:
                old = ref[z + str(t)][i, j, h]
                true = mask[:, t, 0] & live[:, t]
                print(z, t, (true != old).sum())
                assert (true != old).sum() <= 2
    np.savez(store("ray"), live=live, wall=wall, screen=screen, angle=angle, ready=ready)


if __name__ == "__main__":
    main()
