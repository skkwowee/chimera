"""Observer evidence over candidate exits. Candidate coordinates use
only the last pose and frozen target height. Later viewer poses and
smokes are available only for retrospective or as-of-now updates."""

from pathlib import Path

import numpy as np
from crocoiteaxinitegrid16 import FILE as GRID
from crocoiteaxinitegrid16 import POINTS, RAW, RAY, ROOT, degrees, development, rotate, sample
from crocoitelapisray16 import TriangleMesh, cast, clouds, rtcore_scene

FILE = ROOT / "crocoiteaxinitecast-local.npz"


def main():
    z = sample()
    d = development()[0]
    with np.load(GRID) as a, np.load(RAW) as b, np.load(RAY) as c:
        ix = a["index"]
        s = a["s"]
        q = a["q"][ix]
        j = a["j"][ix]
        v = a["u"][ix]
        u = a["viewer"]
        yaw = a["yaw"][ix]
        step = rotate(POINTS[None], yaw[:, None])
        velocity = a["speed"][ix]
        origin = a["now"][ix]
        tick = j[:, None] + np.arange(9)
        obs = b["x"][q[:, None], tick, u[:, None]]
        real = b["x"][q[:, None], tick, v[:, None]]
        off = b["off"][tick]
        sight = c["seen"][q[:, None], tick, u[:, None], v[:, None]]
        target_live = real[:, :, 5] > 0
        viewer_live = obs[:, :, 5] > 0
        valid = off <= z["remaining"][s[q], None]
        np.testing.assert_array_equal(s, b["s"])
        assert sight[:, 0].all() and not sight[:, 1].any()
    meta = d.iloc[np.repeat(z["r"][s[q]], 9)].reset_index(drop=True)
    meta["seconds"] = ((z["t"][s[q]] - z["start"][s[q]])[:, None] + off).ravel() / 64
    fog = clouds(meta)
    # Twenty-five velocity cells plus raw velocity and the real target.
    motion = np.concatenate([step, velocity[:, None]], axis=1)
    target = np.broadcast_to(origin[:, None, None], (len(ix), 9, 27, 15)).copy()
    target[:, :, :26, :2] += motion[:, None] * np.arange(9)[None, :, None, None] / 8
    target[:, :, 26] = real
    flat = target.reshape(-1, 27, 15)
    observer = obs.reshape(-1, 15)
    line = np.zeros(flat.shape[:2], bool)
    for name, ids in meta.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="f").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        for part in np.array_split(ids, 1 + len(ids) // 600):
            r = np.repeat(part, 27)
            line[part] = cast(scene, fog, r, observer[r], flat[part].reshape(-1, 15)).reshape(-1, 27)
        del mesh, scene, tri
    theta = degrees(np.concatenate([observer[:, None], flat], 1))[:, 0, 1:]
    seen = (line & (theta <= 45) & (observer[:, 14, None] <= 0)).reshape(len(ix), 9, 27)
    seen &= (viewer_live & valid)[:, :, None]
    active = target_live & viewer_live & valid
    np.testing.assert_array_equal(seen[:, :, 26] & active, sight & valid)
    print(len(ix), active.sum(0), sight.sum(0), flush=True)
    np.savez(
        FILE,
        ix=ix,
        s=s,
        q=q,
        j=j,
        u=u,
        v=v,
        seen=seen[:, :, :26],
        truth=sight & valid,
        valid=valid,
        active=active,
        target_live=target_live,
        viewer_live=viewer_live,
        off=off,
    )


if __name__ == "__main__":
    main()
