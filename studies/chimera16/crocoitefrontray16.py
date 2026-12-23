"""All live opposed pairs at the +32 clock. Keep every eligible board,
including those with no subsequent sampled opening. Frozen smoke only."""

from pathlib import Path

import numpy as np
import pandas as pd
from crocoitebreakland16 import FILE as LAND
from crocoitebreakray16 import OUT, ROOT, TriangleMesh, at, cast, clear, clouds, development, eye, rtcore_scene, sample

FILE = ROOT.parent / "crocoitefrontray-board-local.npz"


def main():
    z = sample()
    with np.load(LAND) as f:
        s = f["s"][::2]
        j = f["v"][::2]
        np.testing.assert_array_equal(f["p"][::2], z["i"][s])
    assert len(s) == len(np.unique(s))
    d = development()[0]
    x = at(z, 32)[s]
    prev = at(z, 24)[s]
    live = x[:, :, 5] > 0
    meta = d.iloc[z["r"][s]].reset_index(drop=True)
    meta["seconds"] = (z["t"][s] + 32 - z["start"][s]) / 64
    fog = clouds(meta)

    def norm(a):
        return np.linalg.norm(a, axis=2, keepdims=True)

    delta = x[:, :, :3] - prev[:, :, :3]
    delta[:, :, 2] = 0
    delta *= np.minimum(1.0, 32 / norm(delta).clip(1))
    slot = np.arange(10)
    enemy = slot[:, None] // 5 != slot // 5
    allowed = live[:, :, None] & live[:, None, :] & enemy
    dist = np.linalg.norm(x[:, :, None, :3] - x[:, None, :, :3], axis=3)
    team = (~enemy) & live[:, None, :] & (slot[:, None] != slot)
    peer = np.where(team, dist, np.inf).argmin(2)
    wrong = delta[np.arange(len(x))[:, None], peer]
    wrong = np.where(team.any(2)[:, :, None], wrong / norm(wrong).clip(0.01) * norm(delta), 0)
    moves = np.zeros((*allowed.shape, 4, 3), bool)
    rows = []
    for name, ix in meta.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        r, i, k = np.where(allowed[ix])
        b = ix[r]
        src, dst = x[b, i], x[b, k]
        now = cast(scene, fog, b, src, dst)
        np.testing.assert_array_equal(now, z["view"][s[b], 7, i, k])
        for m, (left, right) in enumerate(((delta, delta), (-delta, -delta), (wrong, delta), (delta, wrong))):
            for step, length in enumerate((1, 2, 4)):
                a, c = src.copy(), dst.copy()
                a[:, :3] += left[b, i] * length
                c[:, :3] += right[b, k] * length
                valid = clear(scene, eye(src), eye(a)) & clear(scene, eye(dst), eye(c))
                moves[b, i, k, m, step] = valid & cast(scene, fog, b, a, c)
        rows.append(dict(map=name, n=len(ix), pairs=len(b), now=now.sum(), projected=moves[ix, :, :, 0].any(3).sum()))
        print(name, len(ix), flush=True)
        del mesh, scene, tri
    np.savez(FILE, s=s, j=j, moves=moves, peer=peer, has=team.any(2))
    pd.DataFrame(rows).to_csv(OUT / "crocoitefrontray.csv", index=False)


if __name__ == "__main__":
    main()
