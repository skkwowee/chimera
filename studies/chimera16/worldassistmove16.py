"""Project eligible helpers toward a fixed victim. Development spectator use only."""

from pathlib import Path

import numpy as np
from sight16 import TriangleMesh, clear, rtcore_scene
from worldassistclock16 import main, rays, rotate
from worldassistlate16 import evaluate


def project(d, u, i, b, now, options, *, target=None):
    eye = now[:, :, :3].copy()
    eye[:, :, 2] += 64 - 18 * now[:, :, 11]
    chest = now[:, :, :3].copy()
    chest[:, :, 2] += 45 - 14 * now[:, :, 11]
    out = np.zeros((*options.shape[:2], 3), bool)
    for name, ix in d.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        sel = np.flatnonzero(np.isin(u, ix))
        r = u[sel]
        head = eye[r, i[sel]]
        body = chest[r, i[sel]]

        def trace(scene, top, torso, stride):
            moving = np.linalg.norm(stride, axis=1) > 0
            shift = np.zeros_like(top)
            for step in range(1, 9):
                for pos in (top, torso):
                    if moving.any():
                        start = (pos + shift)[moving]
                        moving[moving] = clear(scene, start, start + stride[moving])
                shift[moving] += stride[moving]
                if step in (2, 4, 8):
                    yield shift.copy()

        for j in range(options.shape[1]):
            src = trace(scene, head, body, options[sel, j])
            top = eye[r, b[r]]
            torso = chest[r, b[r]]
            dst = trace(scene, top, torso, target[sel, j]) if target is not None else (0, 0, 0)
            for k, (one, two) in enumerate(zip(src, dst, strict=True)):
                out[sel, j, k] = clear(scene, head + one, top + two) | clear(scene, head + one, torso + two)
        del mesh, scene, tri
    return out


def strides(u, i, allowed, past, now):
    peer = rotate(allowed)[u, i]
    assert allowed[u, peer].all()
    assert ((peer == i) == (allowed.sum(1)[u] == 1)).all()
    valid = past[:, :, 5] > 0
    step = (now[:, :, :3] - past[:, :, :3]) / 2
    step[:, :, 2] = 0
    step[~valid] = 0
    step *= np.minimum(1, 31.25 / np.linalg.norm(step, axis=2, keepdims=True).clip(min=1))
    own = step[u, i]
    yaw = np.deg2rad(now[u, i, 3])
    left = 25 * np.stack([-np.sin(yaw), np.cos(yaw), np.zeros_like(yaw)], 1)
    return valid, step, own, left, peer


def study(d, u, i, allowed, designs, y, wait, prior, discharge, past, now, b, age):
    valid, step, own, left, peer = strides(u, i, allowed, past, now)
    options = np.stack([own, -own, step[u, peer], left, -left], 1)
    angles = np.arange(8) * np.pi / 4
    compass = 25 * np.stack([np.cos(angles), np.sin(angles), np.zeros(8)], 1).astype(own.dtype)
    options = np.concatenate([options, np.broadcast_to(compass, (len(u), 8, 3))], axis=1)
    grid = project(d, u, i, b, now, options)
    wall, smoke = rays(d, now, age / 64)
    present = wall[u, i, b[u]]
    speed = np.c_[
        designs["aim"],
        present,
        smoke[u, i, b[u]],
        valid[u, i],
        np.linalg.norm(own, axis=1) / 31.25,
    ]
    fixed = np.c_[speed, grid[:, 3:5].reshape(len(u), -1)]
    ring = grid[:, 5:].mean(1)
    designs["speed"] = speed
    designs["ring"] = np.c_[speed, ring]
    designs["ring_motion"] = np.c_[speed, ring, grid[:, 0]]
    designs["ring_reverse"] = np.c_[speed, ring, grid[:, 1]]
    designs["corner"] = fixed
    for j, key in enumerate(["motion", "reverse", "peer"]):
        designs[key] = np.c_[fixed, grid[:, j]]
    print("edges, missing, new by half", len(u), (~valid[u, i]).sum(), grid[~present, :, 1].sum(0), flush=True)
    evaluate(
        d,
        u,
        i,
        allowed,
        designs,
        y,
        wait,
        prior,
        discharge,
        variants=["speed", "corner", "motion", "reverse", "peer", "ring", "ring_motion", "ring_reverse"],
        prefix="worldassistmove16",
    )


if __name__ == "__main__":
    main(extension=study, motion=True)
