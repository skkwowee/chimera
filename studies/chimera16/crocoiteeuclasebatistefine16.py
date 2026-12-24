"""Project both players through a local sweep. Compare moving one, both or neither."""

import numpy as np
from crocoiteeuclasebatistefit16 import bob, data, read, store
from crocoiteeuclaselumenfield16 import rotate
from recoverfield16 import Path, TriangleMesh, clear, rtcore_scene


def main():
    _, d, *_ = data()
    o, t = [read(k, bob) for k in ["data", "task"]]
    g = read("ray", store)
    m = t["ally"]
    i, j, u = [t[k][m] for k in ["i", "j", "u"]]
    alt = rotate(o["live"])
    x = o["x"].astype("f")
    steps = np.arange(1, 65)

    def gen(p):
        now = x[i, 64, p]
        out = {}
        for tag, h, end, sign in [
            ("same", p, 64, 0),
            ("both", p, 64, 1),
            ("back", p, 64, -1),
            ("wrong", alt[i, p], 64, 1),
            ("old", p, 32, 1),
        ]:
            vel = (x[i, end, h, 2:5] - x[i, end - 8, h, 2:5]) / 8
            vel[:, 2] = 0
            future = np.repeat(now[:, None], len(steps), axis=1)
            future[:, :, 2:5] += sign * vel[:, None] * steps[None, :, None]
            out[tag] = future
        out["actual"] = o["later"][i[:, None], steps - 1, p[:, None]].astype("f")
        return out

    source = gen(u)
    target = gen(j)
    variants = {tag: (tag, tag) for tag in source}
    variants.update(
        shooter=("both", "same"), personal=("same", "both"), fixed=("same", "actual"), react=("actual", "same")
    )
    out = {k: np.zeros((len(i), len(steps)), bool) for k in variants}

    def top(p):
        a = p[..., 2:5].copy()
        a[..., 2] += 64 - 18 * p[..., 7]
        return a

    for name, ix in d.iloc[o["r"][i]].groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        for seq in [source, target]:
            for tag in ["both", "back", "wrong", "old"]:
                a = top(seq["same"][ix]).reshape(-1, 3)
                b = top(seq[tag][ix]).reshape(-1, 3)
                valid = (np.linalg.norm(b - a, axis=1) < 0.01) | clear(scene, a, b)
                blocked = ~valid.reshape(len(ix), -1)
                r, h = np.where(blocked)
                seq[tag][ix[r], h] = seq["same"][ix[r], h]
        for key, (left, right) in variants.items():
            a, h = np.where((source[left][ix, :, 0] > 0) & (target[right][ix, :, 0] > 0))
            row = ix[a]
            origin = top(source[left][row, h])
            pose = target[right][row, h]
            torso = pose[:, 2:5].copy()
            torso[:, 2] += 45 - 14 * pose[:, 7]
            out[key][row, h] = clear(scene, origin, torso) | clear(scene, origin, top(pose))
        del mesh, scene, tri
    assert (out["same"] == g["now"]).all()
    np.testing.assert_array_equal(out["fixed"][:, g["steps"] - 1], g["label"])
    out["live"] = (source["actual"][:, :, 0] > 0) & (target["actual"][:, :, 0] > 0)
    np.savez(store("fine"), **out)


if __name__ == "__main__":
    main()
