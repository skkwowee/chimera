"""Extrapolate two players from the last eighth second of demo movement.
Use eye and torso, fixed smoke and no future visibility in these inputs."""

from pathlib import Path

import numpy as np
import pandas as pd
from crocoiteclearancefuture16 import cast
from crocoiteclearanceopen16 import FILE as OPEN
from crocoitecontestscore16 import development, sample
from crocoiteonairray16 import OUT, ROOT, TriangleMesh, clear, clouds, eye, rtcore_scene

FILE = ROOT.parent / "crocoiteclearancemotion-cast-local.npz"
TIMES = (8, 16, 24, 32)


def main():
    z = sample()
    d = development()[0]
    with np.load(OPEN) as f:
        s, h, p, v = [f[k] for k in ("s", "h", "p", "v")]
    meta = d.iloc[z["r"][s]].reset_index(drop=True)
    meta["seconds"] = (z["t"][s] + h - z["start"][s]) / 64
    fog = clouds(meta)
    now = z["x"][s, np.searchsorted(z["off"], h)]
    prev = z["x"][s, np.searchsorted(z["off"], h - 8)]
    delta = now[:, :, :3] - prev[:, :, :3]
    delta[:, :, 2] = 0
    delta *= np.minimum(1.0, 32 / np.linalg.norm(delta, axis=2, keepdims=True).clip(1))
    seen = np.zeros((len(s), 2, len(TIMES), 5), bool)
    rows = []
    for name, ix in meta.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        for lo in range(0, len(ix), 2500):
            j = ix[lo : lo + 2500]
            origin = now[j, p[j]]
            other = now[j, v[j]]
            assert not cast(scene, fog, j, origin, other).any()
            for k, sign in enumerate((1, -1)):
                for b, dt in enumerate(TIMES):
                    a = origin.copy()
                    c = other.copy()
                    a[:, :3] += delta[j, p[j]] * (sign * dt / 8)
                    c[:, :3] += delta[j, v[j]] * (sign * dt / 8)
                    one = clear(scene, eye(origin), eye(a))
                    two = clear(scene, eye(other), eye(c))
                    mine = cast(scene, fog, j, a, other) & one
                    theirs = cast(scene, fog, j, origin, c) & two
                    both = cast(scene, fog, j, a, c) & one & two
                    seen[j, k, b] = np.c_[mine, theirs, both, ~one, ~two]
        del mesh, scene, tri
        for b, t in enumerate(TIMES):
            rows.append(
                dict(
                    map=name,
                    n=len(ix),
                    dt=t,
                    observer=seen[ix, 0, b, 0].sum(),
                    target=seen[ix, 0, b, 1].sum(),
                    joint=seen[ix, 0, b, 2].sum(),
                    reverse=seen[ix, 1, b, 2].sum(),
                )
            )
    np.savez(FILE, s=s, h=h, p=p, v=v, seen=seen)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteclearancemotion.csv", index=False)


if __name__ == "__main__":
    main()
