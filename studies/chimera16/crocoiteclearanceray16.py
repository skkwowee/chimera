"""Test candidate lines with approximate movement clearance. Keep the
original height, current smoke and static map. No future inputs."""

from pathlib import Path

import numpy as np
import pandas as pd
from crocoitecontestscore16 import development, read, sample
from crocoiteonairray16 import OUT, ROOT, TriangleMesh, clear, eye, rtcore_scene
from crocoitetrioray16 import FILE as LINES

FILE = ROOT.parent / "crocoiteclearanceray-hulls-local.npz"


def offsets(x, old):
    src = eye(x)
    delta = src[:, None, :, :] - src[:, :, None, :]
    side = np.stack([-delta[:, :, :, 1], delta[:, :, :, 0], np.zeros_like(delta[:, :, :, 0])], 3)
    side /= np.linalg.norm(side, axis=3, keepdims=True).clip(1)
    step = x[:, :, :3] - old[:, :, :3]
    step[:, :, 2] = 0
    step *= np.minimum(2.0, 64 / np.linalg.norm(step, axis=2, keepdims=True).clip(1))
    return side, step


def clearance(scene, pos, move):
    foot = pos[:, :3]
    shoulder = eye(pos)
    norm = np.linalg.norm(move, axis=1)
    across = np.c_[-move[:, 1], move[:, 0], np.zeros(len(pos), "f")]
    across /= norm[:, None].clip(1)
    body = np.ones(len(pos), bool)
    for height in (18.0, 38.0):
        src = foot.copy()
        src[:, 2] += height
        for shift in (-12, 0, 12):
            p = src + shift * across
            body &= clear(scene, p, p + move)
    for shift in (-12, 12):
        p = shoulder + shift * across
        body &= clear(scene, p, p + move)
    # Require vertical room at destination and nearby floor, allowing steps.
    dst = foot + move
    base = dst.copy()
    base[:, 2] += 18
    body &= clear(scene, base, shoulder + move)
    low = dst.copy()
    low[:, 2] -= 24
    floor = ~clear(scene, base, low)
    # No extra motion is needed for a stationary probe.
    return body | (norm < 1), floor | (norm < 1)


def main():
    z = sample()
    a = read()
    s, h = a["s"], a["h"]
    d = development()[0]
    meta = d.iloc[z["r"][s]].reset_index(drop=True)
    x = z["x"][s, np.searchsorted(z["off"], h)]
    old = z["x"][s, np.searchsorted(z["off"], h - 8)]
    with np.load(LINES) as f:
        for key in ("s", "h"):
            np.testing.assert_array_equal(f[key], a[key])
        line = f["out"]
    body = line.copy()
    ground = line.copy()
    rows = []
    for name, ids in meta.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        for lo in range(0, len(ids), 400):
            m = ids[lo : lo + 400]
            side, step = offsets(x[m], old[m])
            for j in range(1, 7):
                r, p, q = np.where(line[m, :, :, j])
                if not len(r):
                    continue
                move = side[r, p, q] * (48 if j < 3 else 96) if j < 5 else step[r, p]
                if j % 2 == 0:
                    move = -move
                ok, floor = clearance(scene, x[m[r], p], move)
                body[m[r], p, q, j] = ok
                ground[m[r], p, q, j] = ok & floor
        for k in range(1, 7):
            rows.append(
                dict(
                    map=name,
                    probe=k,
                    eye=line[ids, :, :, k].sum(),
                    body=body[ids, :, :, k].sum(),
                    ground=ground[ids, :, :, k].sum(),
                )
            )
        del mesh, scene, tri
        print(name, len(ids), flush=True)
    assert not (ground & ~body).any() and not (body & ~line).any()
    np.savez(FILE, s=s, h=h, body=body, ground=ground)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteclearanceray.csv", index=False)


if __name__ == "__main__":
    main()
