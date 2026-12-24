"""Fixed-shooter ray probes. Only targets use future positions."""

import numpy as np
from crocoiteeuclasebatistefit16 import bob, data, read, store
from crocoiteeuclaselumenfield16 import rotate
from recoverfield16 import Path, TriangleMesh, clear, rtcore_scene


def main():
    _, d, *_ = data()
    o, t, ray = [read(k, bob) for k in ["data", "task", "ray"]]
    mask = t["ally"]
    i, j, u = [t[k][mask] for k in ["i", "j", "u"]]
    other = rotate(o["live"])[i, j]
    x = o["x"]
    own = x[i, 64, j].astype("f")
    origin = x[i, 64, u, 2:5].astype("f")
    origin[:, 2] += 64 - 18 * x[i, 64, u, 7]
    steps = np.array([8, 16, 24, 32, 48, 64])
    poses = {"now": own[:, None]}
    for name, player, end in [("drift", j, 64), ("wrong", other, 64), ("old", j, 32), ("reverse", j, 64)]:
        vel = (x[i, end, player, 2:5] - x[i, end - 8, player, 2:5]).astype("f") / 8
        vel[:, 2] = 0
        if name == "reverse":
            vel = -vel
        future = np.repeat(own[:, None], len(steps), axis=1)
        future[:, :, 2:5] += vel[:, None] * steps[None, :, None]
        poses[name] = future
    poses["label"] = o["later"][i[:, None], steps - 1, j[:, None]].astype("f")
    out = {k: np.zeros(p.shape[:2], bool) for k, p in poses.items()}
    for name, ix in d.iloc[o["r"][i]].groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        for key, p in poses.items():
            a, h = np.where(p[ix, :, 0] > 0)
            row = ix[a]
            pose = p[row, h]
            torso = pose[:, 2:5].copy()
            head = torso.copy()
            torso[:, 2] += 45 - 14 * pose[:, 7]
            head[:, 2] += 64 - 18 * pose[:, 7]
            out[key][row, h] = clear(scene, origin[row], torso) | clear(scene, origin[row], head)
        del mesh, scene, tri
    np.testing.assert_array_equal(out["now"][:, 0], ray["wall0"][i, u, j])
    out["alive"] = poses["label"][:, :, 0] > 0
    out["steps"] = steps
    np.savez(store("ray"), **out)


if __name__ == "__main__":
    main()
