"""Local routes for all live slots and last-sight losses."""

from pathlib import Path

import numpy as np
from crocoitekornerupineraw16 import FILE as EARLY
from crocoitelapisray16 import FILE as RAY
from crocoitelapisray16 import RAW, ROOT, TriangleMesh, degrees, development, rtcore_scene, sample

FILE = ROOT / "crocoiteaxinitegrid-local.npz"
AXIS = np.arange(-2, 3) * 100
POINTS = np.array([(x, y) for x in AXIS for y in AXIS], dtype="f")


def rotate(v, theta):
    x, y = v[..., 0], v[..., 1]
    return np.stack([x * np.cos(theta) - y * np.sin(theta), x * np.sin(theta) + y * np.cos(theta)], -1)


def main():
    z = sample()
    d = development()[0]
    with np.load(RAW) as f, np.load(RAY) as r, np.load(EARLY) as b:
        s = f["s"]
        for bank in (r, b):
            np.testing.assert_array_equal(s, bank["s"])
        x = f["x"]
        seen = r["seen"]
        past = np.concatenate([b["x"][:, [32, 40]], x], axis=1)
        np.testing.assert_allclose(b["x"][:, -1], x[:, 0])
        line = r["line"]
        off = f["off"]
    valid = x[:, :9, :, 5] > 0
    q, j, u = np.where(valid)
    now = x[q, j, u]
    prev = past[q, j + 1, u]
    old = past[q, j, u]
    speed = (now[:, :2] - prev[:, :2]) * 8
    yaw = np.arctan2(speed[:, 1], speed[:, 0])
    yaw = np.where(np.linalg.norm(speed, axis=1) < 5, np.deg2rad(now[:, 3]), yaw)
    angle = yaw[:, None] + np.arange(16, dtype="f") * np.pi / 8
    rays = np.stack([np.cos(angle), np.sin(angle), np.zeros_like(angle)], 2).astype("f")
    reach = np.zeros((len(q), 2, 16), "f")
    frame = d.iloc[z["r"][s[q]]]
    for name, ix in frame.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="f").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        for ids in np.array_split(ix, 1 + len(ix) // 5000):
            for h, height in enumerate((20, 54)):
                start = now[ids, :3].copy()
                start[:, 2] += height
                dist = scene.run(
                    np.repeat(start, 16, axis=0), np.ascontiguousarray(rays[ids].reshape(-1, 3)), query="DISTANCE"
                )
                reach[ids, h] = dist.reshape(-1, 16).clip(0, 300)
        del mesh, scene, tri
    lookup = np.full(valid.shape, -1, int)
    lookup[q, j, u] = np.arange(len(q))
    alive = x[:, 1:10, :, 5] > 0
    lost = seen[:, :9] & ~seen[:, 1:10] & alive[:, :, :, None] & alive[:, :, None, :]
    p, t, viewer, target = np.where(lost)
    index = lookup[p, t, target]
    assert (index >= 0).all()
    np.testing.assert_array_equal(now[index], x[p, t, target])
    recent = np.concatenate([z["view"][s, 6, None], seen[:, :8]], 1)
    v = z["x"][s, 7]
    recent[:, 0] &= (degrees(v) <= 45) & (v[:, :, 14, None] <= 0)
    double = recent[p, t, viewer, target]
    wall = ~line[p, t + 1, viewer, target]
    goal = {}
    for ticks in (32, 64):
        future = x[q, j + ticks // 8, u]
        active = (future[:, 5] > 0) & (off[j] + ticks <= z["remaining"][s[q]])
        pos = rotate(future[:, :2] - now[:, :2], -yaw)
        bins = np.rint(pos * 64 / ticks / 100).clip(-2, 2).astype(int) + 2
        label = np.where(active, bins[:, 0] * 5 + bins[:, 1], 25)
        goal["pos" + str(ticks)] = pos
        goal["label" + str(ticks)] = label
    print(len(q), len(index), double.sum(), wall.sum(), reach.mean(), flush=True)
    np.savez(
        FILE,
        s=s,
        q=q,
        j=j,
        u=u,
        now=now,
        prev=prev,
        old=old,
        yaw=yaw,
        speed=speed,
        reach=reach,
        index=index,
        viewer=viewer,
        double=double,
        wall=wall,
        **goal,
    )


if __name__ == "__main__":
    main()
