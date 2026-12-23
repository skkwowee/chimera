"""Outcome-only sight grid. Head or torso access with static mesh,
sampled active smokes, 45-degree camera cone and flash gate."""

from pathlib import Path

import numpy as np
from crocoiteazuriteray16 import FILE as SINGLE
from crocoiteazuriteray16 import (
    ROOT,
    TriangleMesh,
    cast,
    clouds,
    degrees,
    development,
    rtcore_scene,
    sample,
)
from crocoitelapisraw16 import FILE as RAW

FILE = ROOT / "crocoitelapisray-local.npz"


def main():
    z = sample()
    d = development()[0]
    with np.load(RAW) as a, np.load(SINGLE) as b:
        s = a["s"]
        np.testing.assert_array_equal(s, b["s"])
        x = a["x"]
        off = a["off"]
        pair = b["pair"]
        old = b["seen"]
        check = b["line"]
    n, h = x.shape[:2]
    x = x.reshape(-1, 10, 15)
    meta = d.iloc[np.repeat(z["r"][s], h)].reset_index(drop=True)
    meta["seconds"] = ((z["t"][s] - z["start"][s])[:, None] + off).ravel() / 64
    fog = clouds(meta)
    active = x[:, :, 5] > 0
    valid = pair.repeat(h, axis=0) & active[:, None, :] & active[:, :, None]
    line = np.zeros_like(valid)
    for name, ids in meta.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="f").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        for part in np.array_split(ids, 1 + len(ids) // 1200):
            idx, u, v = np.where(valid[part])
            r = part[idx]
            line[r, u, v] = cast(scene, fog, r, x[r, u], x[r, v])
        del mesh, scene, tri
        print(name, len(ids), flush=True)
    gaze = degrees(x).reshape(n, h, 10, 10)
    line = line.reshape(n, h, 10, 10)
    blind = (x[:, :, 14] > 0).reshape(n, h, 10)
    seen = line & (gaze <= 45) & ~blind[:, :, :, None]
    np.testing.assert_array_equal(line[:, 0], z["view"][s, 7])
    np.testing.assert_array_equal(line[:, 4], check)
    np.testing.assert_array_equal(seen[:, 4], old)
    print(seen.sum((0, 2, 3)))
    np.savez(FILE, s=s, off=off, line=line, seen=seen, gaze=gaze, blind=blind)


if __name__ == "__main__":
    main()
