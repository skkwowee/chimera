"""Can the exposed player break the opponent's line? Test forward,
backward, joint and lateral motion without using a later frame."""

from pathlib import Path

import numpy as np
import pandas as pd
from crocoitebreakray16 import (
    OUT,
    ROOT,
    TriangleMesh,
    at,
    cast,
    clear,
    clouds,
    development,
    eye,
    pairs,
    rtcore_scene,
    sample,
)
from crocoiteclearanceray16 import clearance

FILE = ROOT.parent / "crocoitebreaksim-escape-local.npz"


def main():
    z = sample()
    s, i, j = pairs(z)
    d = development()[0]
    meta = d.iloc[z["r"][s]].reset_index(drop=True)
    meta["seconds"] = (z["t"][s] - z["start"][s]) / 64
    fog = clouds(meta)
    x = at(z, 0)[s]
    prev = at(z, -8)[s]
    delta = x[:, :, :3] - prev[:, :, :3]
    delta[:, :, 2] = 0
    delta *= np.minimum(1.0, 32 / np.linalg.norm(delta, axis=2, keepdims=True).clip(1))
    move = np.zeros((len(s), 2, 2, 4, 5), bool)
    side = np.zeros((len(s), 2, 2, 3, 3), bool)
    rows = []
    for name, ids in meta.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        for role, (src, dst) in enumerate(((i, j), (j, i))):
            p, q = src[ids], dst[ids]
            a, b = x[ids, p], x[ids, q]
            assert cast(scene, fog, ids, a, b).all()
            vec = eye(b) - eye(a)
            lateral = np.c_[-vec[:, 1], vec[:, 0], np.zeros(len(vec), "f")]
            lateral /= np.linalg.norm(lateral, axis=1, keepdims=True).clip(1)
            for m, sign in enumerate((1, -1)):
                for k in range(4):
                    w, v = a.copy(), b.copy()
                    w[:, :3] += delta[ids, p] * sign * (k + 1)
                    v[:, :3] += delta[ids, q] * sign * (k + 1)
                    one = clear(scene, eye(a), eye(w))
                    two = clear(scene, eye(b), eye(v))
                    target = ~cast(scene, fog, ids, a, v) & two
                    observer = ~cast(scene, fog, ids, w, b) & one
                    joint = ~cast(scene, fog, ids, w, v) & one & two
                    move[ids, role, m, k] = np.c_[target, observer, joint, ~two, ~one]
                for k, length in enumerate((24, 48, 96)):
                    offset = lateral * length * sign
                    v = b.copy()
                    v[:, :3] += offset
                    exit_line = ~cast(scene, fog, ids, a, v) & clear(scene, eye(b), eye(v))
                    hull, floor = clearance(scene, b, offset)
                    side[ids, role, m, k] = np.c_[exit_line, exit_line & hull, exit_line & hull & floor]
        del mesh, scene, tri
        rows.append(
            dict(
                map=name,
                n=len(ids),
                forward=move[ids, :, 0, :, 0].any(2).sum(),
                back=move[ids, :, 1, :, 0].any(2).sum(),
                lateral=side[ids, :, :, :, 0].any((2, 3)).sum(),
                ground=side[ids, :, :, :, 2].any((2, 3)).sum(),
            )
        )
        print(name, len(ids), flush=True)
    np.savez(FILE, s=s, i=i, j=j, move=move, side=side)
    pd.DataFrame(rows).to_csv(OUT / "crocoitebreaksim.csv", index=False)


if __name__ == "__main__":
    main()
