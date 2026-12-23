"""Visibility along extrapolated horizontal demo motion, frozen landmarks and smokes."""

from pathlib import Path

import numpy as np
from crocoiteeuclaseopalscore16 import OUT, load
from crocoitefeedray16 import TriangleMesh, cast, clear, clouds, eye, rtcore_scene

FILE = OUT / "crocoiteeuclaseazuriteray-local.npz"


def main():
    b, z, d, _ = load()
    s = b["s"]
    x = z["x"][s, 4]
    assert z["off"][1] == -16
    velocity = x[:, :, :3] - z["x"][s, 1, :, :3]
    velocity[:, :, 2] = 0
    velocity *= np.minimum(1, 66 / np.linalg.norm(velocity, axis=-1, keepdims=True).clip(1))
    meta = d.iloc[z["r"][s]].reset_index(drop=True)
    meta["seconds"] = (z["t"][s] - z["start"][s]) / 64
    fog = clouds(meta)
    live = b["mask"]
    out = {mode: np.zeros((*live.shape, 3), bool) for mode in ("forward", "reverse", "observer", "target", "clearpath")}
    for name, ids in meta.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        r, i, k = np.where(live[ids])
        for part in np.array_split(np.arange(len(r)), 1 + len(r) // 7000):
            n = ids[r[part]]
            a = i[part]
            v = 5 * (1 - a // 5) + k[part]
            left = x[n, a]
            right = x[n, v]
            np.testing.assert_array_equal(cast(scene, fog, n, left, right), z["view"][s[n], 3, a, v])
            for col, step in enumerate((0.5, 1, 2)):
                for sign in (1, -1):
                    l = left.copy()
                    o = right.copy()
                    l[:, :3] += velocity[n, a] * step * sign
                    o[:, :3] += velocity[n, v] * step * sign
                    lv = clear(scene, eye(left), eye(l))
                    ov = clear(scene, eye(right), eye(o))
                    l[~lv] = left[~lv]
                    o[~ov] = right[~ov]
                    idx = n, a, k[part], col
                    out["forward" if sign == 1 else "reverse"][idx] = cast(scene, fog, n, l, o)
                    if sign == 1:
                        out["observer"][idx] = cast(scene, fog, n, l, right)
                        out["target"][idx] = cast(scene, fog, n, left, o)
                        out["clearpath"][idx] = lv & ov
        del mesh, scene, tri
        print(name, len(r), flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
