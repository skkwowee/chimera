"""Can the exposed player break the opponent's line? Test forward,
nearest teammate and lagged motion without using a later frame."""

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

FILE = ROOT.parent / "crocoitebreakpeer-escape-local.npz"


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
    nearest = np.linalg.norm(x[:, :, None, :3] - x[:, None, :, :3], axis=3)
    slot = np.arange(10)
    live = (x[:, :, 5] > 0) & (prev[:, :, 5] > 0)
    peer = live[:, None, :] & (slot[:, None] // 5 == slot // 5) & (slot[:, None] != slot)
    k = np.where(peer, nearest, np.inf).argmin(2)
    other = delta[np.arange(len(s))[:, None], k]

    def norm(a):
        return np.linalg.norm(a, axis=2, keepdims=True)

    proxy = np.where(peer.any(2)[:, :, None], other / norm(other).clip(0.01) * norm(delta), 0)
    past = prev[:, :, :3] - at(z, -16)[s, :, :3]
    past[:, :, 2] = 0
    past = past / norm(past).clip(0.01) * norm(delta)
    move = np.zeros((len(s), 2, 6, 4, 5), bool)
    rows = []
    for name, ids in meta.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        for role, (src, dst) in enumerate(((i, j), (j, i))):
            p, q = src[ids], dst[ids]
            a, b = x[ids, p], x[ids, q]
            assert cast(scene, fog, ids, a, b).all()
            for m, (dp, dq) in enumerate(
                ((delta, delta), (delta, proxy), (proxy, delta), (proxy, proxy), (past, past), (delta * 0, delta * 0))
            ):
                for k in range(4):
                    w, v = a.copy(), b.copy()
                    w[:, :3] += dp[ids, p] * (k + 1)
                    v[:, :3] += dq[ids, q] * (k + 1)
                    one = clear(scene, eye(a), eye(w))
                    two = clear(scene, eye(b), eye(v))
                    target = ~cast(scene, fog, ids, a, v) & two
                    observer = ~cast(scene, fog, ids, w, b) & one
                    joint = ~cast(scene, fog, ids, w, v) & one & two
                    move[ids, role, m, k] = np.c_[target, observer, joint, ~two, ~one]
        del mesh, scene, tri
        for m in range(6):
            rows.append(
                dict(
                    map=name,
                    n=len(ids),
                    mode=m,
                    actor=move[ids, :, m, :, 0].any(2).sum(),
                    observer=move[ids, :, m, :, 1].any(2).sum(),
                    joint=move[ids, :, m, :, 2].any(2).sum(),
                )
            )
        print(name, len(ids), flush=True)
    np.savez(FILE, s=s, i=i, j=j, move=move, peer=peer.any(2))
    pd.DataFrame(rows).to_csv(OUT / "crocoitebreakpeer.csv", index=False)


if __name__ == "__main__":
    main()
