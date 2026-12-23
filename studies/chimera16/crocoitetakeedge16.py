"""Independent lateral clearance field at the live +32 clock.
Probe both participants and retain direction for motion alignment."""

from pathlib import Path

import numpy as np
import pandas as pd
from crocoitetakenet16 import FILE as PLAY
from crocoitetakeray16 import OUT, ROOT, TriangleMesh, at, cast, clear, clouds, development, eye, rtcore_scene, sample

FILE = ROOT.parent / "crocoitetakeedge-probe-local.npz"


def main():
    z = sample()
    with np.load(PLAY) as f:
        s, p, w = [f[k] for k in ("s", "p", "w")]
    d = development()[0]
    meta = d.iloc[z["r"][s]].reset_index(drop=True)
    meta["seconds"] = (z["t"][s] + 32 - z["start"][s]) / 64
    fog = clouds(meta)
    x = at(z, 32)
    prev = at(z, 24)
    field = np.zeros((len(s), 2, 2, 5), bool)
    speed = np.zeros((len(s), 2), "f")
    rows = []
    for name, ids in meta.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        a, b = x[s[ids], w[ids]], x[s[ids], p[ids]]
        assert not cast(scene, fog, ids, a, b).any()
        vec = eye(b) - eye(a)
        lateral = np.c_[-vec[:, 1], vec[:, 0], np.zeros(len(vec), "f")]
        lateral /= np.linalg.norm(lateral, axis=1, keepdims=True).clip(1)
        for side, person in enumerate((w, p)):
            u = person[ids]
            speed[ids, side] = ((x[s[ids], u, :3] - prev[s[ids], u, :3]) * lateral).sum(1)
            for j, sign in enumerate((1, -1)):
                for k, dist in enumerate((12, 24, 48, 96, 128)):
                    first, last = a.copy(), b.copy()
                    src, dst = (first, a) if side == 0 else (last, b)
                    src[:, :3] += sign * dist * lateral
                    field[ids, side, j, k] = clear(scene, eye(src), eye(dst)) & cast(scene, fog, ids, first, last)
        del mesh, scene, tri
        rows.append(
            dict(map=name, n=len(ids), observer=field[ids, 0].any((1, 2)).sum(), enemy=field[ids, 1].any((1, 2)).sum())
        )
        print(rows[-1], flush=True)
    np.savez(FILE, s=s, w=w, p=p, field=field, speed=speed)
    pd.DataFrame(rows).to_csv(OUT / "crocoitetakeedge.csv", index=False)


if __name__ == "__main__":
    main()
