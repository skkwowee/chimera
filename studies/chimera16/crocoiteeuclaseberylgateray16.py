"""Local map casts on all living teammate to shooter pairs. Synthetic
offsets measure ray clearance only. Smoke stays fixed at the cached frame."""

from pathlib import Path

import numpy as np
from crocoiteeuclaseberylgatenet16 import OUT, dataset
from crocoiteeuclaseopalscore16 import load
from crocoitefeedray16 import TriangleMesh, cast, clear, clouds, eye, rtcore_scene

FILE = OUT / "crocoiteeuclaseberylgateray-local.npz"


def main():
    c = dataset()
    b, z, d, _ = load()
    s = b["s"][c["row"]]
    stamp = c["stamp"]
    h = np.searchsorted(z["off"], stamp)
    prev = np.searchsorted(z["off"], stamp - 8)
    np.testing.assert_array_equal(z["off"][prev], stamp - 8)
    x = z["x"][s, h]
    earlier = z["x"][s, prev]
    meta = d.iloc[c["rid"]].reset_index(drop=True)
    meta["seconds"] = (z["t"][s] + stamp - z["start"][s]) / 64
    fog = clouds(meta)
    live = c["live"]
    i = c["mates"]
    j = c["rival"][:, None]
    out = dict(flash=(x[np.arange(len(s))[:, None], i, 14] > 0) & live)
    for key, offset in (("now", stamp), ("old", stamp - 16)):
        q = np.searchsorted(z["hs"], offset)
        np.testing.assert_array_equal(z["hs"][q], offset)
        for name in ("view", "veil"):
            out[key + name] = z[name][s[:, None], q[:, None], i, j] & live
        assert not (out[key + "view"] & out[key + "veil"]).any()
    delta = x[:, :, :3] - earlier[:, :, :3]
    delta[:, :, 2] = 0
    delta *= np.minimum(1, 32 / np.linalg.norm(delta, axis=2, keepdims=True).clip(1))
    for name, ids in meta.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        r, k = np.where(live[ids])
        n = ids[r]
        a = i[n, k]
        v = c["rival"][n]
        left = x[n, a]
        right = x[n, v]
        np.testing.assert_array_equal(cast(scene, fog, n, left, right), out["nowview"][n, k])
        diff = left[:, :3] - right[:, :3]
        perp = np.stack([-diff[:, 1], diff[:, 0], np.zeros(len(n))], 1)
        perp /= np.linalg.norm(perp, axis=1, keepdims=True).clip(1)
        for label, dl, dr in (
            ("both", delta[n, a], delta[n, v]),
            ("helper", delta[n, a], 0),
            ("enemy", 0, delta[n, v]),
            ("side", perp * 24, 0),
            ("escape", 0, perp * 24),
        ):
            for mult in (-2, -1, 1, 2):
                l = left.copy()
                u = right.copy()
                l[:, :3] += dl * mult
                u[:, :3] += dr * mult
                valid = clear(scene, eye(left), eye(l)) if not np.isscalar(dl) else np.ones(len(n), bool)
                if not np.isscalar(dr):
                    valid &= clear(scene, eye(right), eye(u))
                seen = cast(scene, fog, n, l, u)
                out.setdefault(label + str(mult), np.zeros_like(live))[n, k] = valid & seen
        del mesh, scene, tri
        print(name, len(n), flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
