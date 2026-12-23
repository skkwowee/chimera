"""At a fresh gunshot with reciprocal lines select the best-aligned live
opponent. Reconstruct lost lines only at active checkpoints."""

from pathlib import Path

import numpy as np
import pandas as pd
from crocoiteclearancefuture16 import cast
from crocoiteonairpair16 import at, degrees, development, events, sample
from crocoiteonairray16 import OUT, ROOT, TriangleMesh, clear, clouds, eye, rtcore_scene

FILE = ROOT.parent / "crocoitebreakray-casts-local.npz"
TIMES = np.array([8, 16, 24, 32, 48, 64])


def pairs(z):
    x = at(z, 0)
    idx = np.arange(len(x))
    i = z["i"]
    ray = z["view"][:, 3]
    theta = np.where(ray[idx, i] & ray[idx, :, i], degrees(x)[idx, i], 181.0)
    j = theta.argmin(1)
    ok = theta.min(1) <= 15
    for p in (i, j):
        ok &= events_at(z, p)
    return idx[ok], i[ok], j[ok]


def events_at(z, p):
    idx = np.arange(len(p))
    return (at(z, 0)[idx, p, 5] > 0) & (at(z, -1)[idx, p, 5] > 0)


def main():
    z = sample()
    d = development()[0]
    s, i, j = pairs(z)
    count = events(z)
    start = z["t"][s]
    meta = d.iloc[z["r"][s]].reset_index(drop=True)
    meta["seconds"] = (start - z["start"][s]) / 64
    fog = clouds(meta)
    x = at(z, 0)[s]
    end = np.minimum(z["remaining"][s], z["plant"][s] - start - 1)
    out = np.zeros((len(s), len(TIMES), 2, 6), bool)
    status = np.zeros((len(s), len(TIMES)), int)
    for k, t in enumerate(TIMES):
        gone = (
            count(
                "dead",
                0,
                np.minimum(end, t)[:, None],
                (100 * z["r"][s, None].astype(np.int64) + np.stack([i, j], 1)) * 10**7 + start[:, None],
            )
            > 0
        )
        status[:, k] = np.select(
            [gone.all(1), gone[:, 0], gone[:, 1], (end < t) & (z["plant"][s] - start <= z["remaining"][s]), end < t],
            [3, 1, 2, 4, 5],
            0,
        )
        later = at(z, t)[s]
        missing = (later[np.arange(len(s)), i, 5] <= 0) | (later[np.arange(len(s)), j, 5] <= 0)
        status[(status[:, k] == 0) & missing, k] = 6
    for name, ids in meta.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        for k, t in enumerate(TIMES):
            b = ids[status[ids, k] == 0]
            if not len(b):
                continue
            new = at(z, t)[s]
            smoke = clouds(meta.assign(seconds=meta.seconds + t / 64))
            for role, (src, dst) in enumerate(((i, j), (j, i))):
                p, q = src[b], dst[b]
                a, c = x[b, p], x[b, q]
                w, v = new[b, p], new[b, q]
                actual = cast(scene, smoke, b, w, v)
                frozen = cast(scene, fog, b, w, v)
                target = cast(scene, fog, b, a, v)
                observer = cast(scene, fog, b, w, c)
                head = clear(scene, eye(w), eye(v))
                body = v[:, :3].copy()
                body[:, 2] += 45 - 14 * v[:, 11]
                wall = head | clear(scene, eye(w), body)
                out[b, k, role] = np.c_[actual, frozen, target, observer, wall, actual & (w[:, 14] <= 0)]
                if t <= 32:
                    np.testing.assert_array_equal(actual, z["view"][s[b], np.searchsorted(z["hs"], t), p, q])
        del mesh, scene, tri
        print(name, len(ids), flush=True)
    rows = []
    for k, t in enumerate(TIMES):
        ok = status[:, k] == 0
        for role in (0, 1):
            a, f, b, c, w, _ = out[:, k, role].T
            rows.append(
                dict(
                    role=role,
                    tick=t,
                    n=len(s),
                    both_live=ok.sum(),
                    blocked=(ok & ~a).sum(),
                    mover=(ok & ~a & ~f & ~b & c).sum(),
                    smoke=(ok & ~a & w).sum(),
                    **dict(
                        zip(
                            ["shooter", "opponent", "both", "plant", "end", "missing"],
                            np.bincount(status[:, k], minlength=7)[1:],
                            strict=True,
                        )
                    ),
                )
            )
    np.savez(FILE, s=s, i=i, j=j, status=status, out=out, end=end)
    pd.DataFrame(rows).to_csv(OUT / "crocoitebreakray.csv", index=False)


if __name__ == "__main__":
    main()
