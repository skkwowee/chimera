"""Who still covers the opening killer's location after the read?
Freeze only the target. Updating geometry, smoke and flash are labels."""

from pathlib import Path

import numpy as np
from crocoitehambergitelocal16 import FILE as LOCAL
from crocoitelapisray16 import FILE as RAY
from crocoitelapisray16 import (
    RAW,
    ROOT,
    TriangleMesh,
    cast,
    clouds,
    degrees,
    development,
    rtcore_scene,
    sample,
)

FILE = ROOT / "crocoitekornerupinelane-local.npz"


def main():
    z = sample()
    d = development()[0]
    with np.load(LOCAL) as a, np.load(RAW) as b, np.load(RAY) as c:
        s = a["s"]
        q, u, k = a["q"], a["u"], a["killer"]
        for f in (b, c):
            np.testing.assert_array_equal(f["s"], s)
        x = b["x"]
        off = b["off"]
        actual = c["seen"][q, :, u, k]
        check = c["line"][q, 0, u, k]
    h = len(off)
    ids = np.repeat(z["r"][s], h)
    meta = d.iloc[ids].reset_index(drop=True)
    meta["seconds"] = ((z["t"][s] - z["start"][s])[:, None] + off).ravel() / 64
    fog = clouds(meta)
    rows = q[:, None] * h + np.arange(h)
    alive = (x[q, :, u, 5] > 0) & (off <= z["remaining"][s[q], None])
    pose = x[q, :, u]
    anchors = z["x"][s[q], 8, k]
    line = np.zeros_like(alive)
    for name, indices in meta.groupby("map").indices.items():
        mesh_data = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="f").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, mesh_data)
        p, t = np.where(alive & np.isin(rows, indices))
        for sub in np.array_split(np.arange(len(p)), 1 + len(p) // 12000):
            i, j = p[sub], t[sub]
            line[i, j] = cast(scene, fog, rows[i, j], pose[i, j], anchors[i])
        del mesh, scene, mesh_data
    np.testing.assert_array_equal(line[:, 0], check)

    def watch(state, available):
        obs = state.reshape(-1, 15)
        duo = np.stack([obs, np.repeat(anchors, h, axis=0)], 1)
        angle = degrees(duo)[:, 0, 1].reshape(line.shape)
        return available & (angle <= 45) & (pose[:, :, 14] <= 0) & alive

    frozen = watch(pose, line)
    np.testing.assert_array_equal(frozen[:, 0], actual[:, 0])
    move = pose.copy()
    move[:, :, 3:5] = move[:, 0:1, 3:5]
    fixed = watch(move, line)
    rotate = pose.copy()
    rotate[:, :, :3] = rotate[:, 0:1, :3]
    rotate[:, :, 11] = rotate[:, 0:1, 11]
    swivel = watch(rotate, line[:, :1])
    print(frozen.sum(0), actual.sum(0))
    np.savez(
        FILE,
        s=s,
        q=q,
        u=u,
        k=k,
        off=off,
        alive=alive,
        frozen=frozen,
        actual=actual,
        move=fixed,
        swivel=swivel,
        line=line,
    )


if __name__ == "__main__":
    main()
