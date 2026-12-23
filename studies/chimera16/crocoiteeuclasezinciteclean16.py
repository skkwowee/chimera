"""Visibility along extrapolated horizontal demo motion, frozen landmarks and smokes."""

from pathlib import Path

import numpy as np
from crocoiteeuclaseopalscore16 import OUT, load
from crocoitefeedray16 import TriangleMesh, cast, clear, clouds, eye, rtcore_scene

FILE = OUT / "crocoiteeuclasezinciteclean-local.npz"


def main():
    b, z, d, _ = load()
    s = b["s"]
    x = z["x"][s, 4]
    np.testing.assert_array_equal(z["off"][:5], [-32, -16, -8, -1, 0])
    # Interpolate missing historical -8 rows using preforecast positions only.
    bad = (z["x"][s, 2, :, 5] <= 0) & b["alive"]
    rows, slots = np.where(bad)
    z["x"][s[rows], 2, slots] = (z["x"][s[rows], 1, slots] + x[rows, slots]) * 0.5

    def velocity(i, j):
        v = (z["x"][s, j, :, :3] - z["x"][s, i, :, :3]) * (16 / (z["off"][j] - z["off"][i]))
        v[:, :, 2] = 0
        return v * np.minimum(1, 66 / np.linalg.norm(v, axis=-1, keepdims=True).clip(1))

    recent = velocity(2, 4)
    previous = velocity(1, 2)

    def norm(v):
        return np.linalg.norm(v, axis=-1, keepdims=True)

    slowdown = np.clip(1 - (recent * previous).sum(-1, keepdims=True) / norm(previous).clip(5) ** 2, 0, 1)
    slowdown *= np.clip(norm(previous) / 18, 0, 1)

    def paths(step):
        drag = 0.42 * (1 - np.exp(-step / 0.42))
        return dict(
            short=recent * step,
            old=previous * step,
            instant=velocity(3, 4) * step,
            brake=recent * (step * (1 - slowdown) + drag * slowdown),
            stop=recent * drag,
            reverse=-recent * step,
            forward=velocity(1, 4) * step,
        )

    offsets = [paths(k) for k in (0.5, 1, 2)]
    meta = d.iloc[z["r"][s]].reset_index(drop=True)
    meta["seconds"] = (z["t"][s] - z["start"][s]) / 64
    fog = clouds(meta)
    live = b["mask"]
    out = {mode: np.zeros((*live.shape, 3), bool) for mode in offsets[0]}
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
            for col, paths_at_t in enumerate(offsets):
                for mode, offset in paths_at_t.items():
                    l = left.copy()
                    o = right.copy()
                    l[:, :3] += offset[n, a]
                    o[:, :3] += offset[n, v]
                    lv = clear(scene, eye(left), eye(l))
                    ov = clear(scene, eye(right), eye(o))
                    l[~lv] = left[~lv]
                    o[~ov] = right[~ov]
                    idx = n, a, k[part], col
                    out[mode][idx] = cast(scene, fog, n, l, o)
        del mesh, scene, tri
        print(name, len(r), flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
