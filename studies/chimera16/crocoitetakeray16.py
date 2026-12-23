"""At +32 keep every live member of the focal player's side.
Forecast lines to the original opponent using only information through +32.
Actual +48 and +64 rays and frozen alternatives are labels only."""

from pathlib import Path

import numpy as np
import pandas as pd
from crocoitebreakland16 import FILE as LAND
from crocoitebreakray16 import (
    OUT,
    ROOT,
    TriangleMesh,
    at,
    cast,
    clear,
    clouds,
    degrees,
    development,
    events,
    eye,
    rtcore_scene,
    sample,
)

FILE = ROOT.parent / "crocoitetakeray-live-local.npz"


def main():
    z = sample()
    with np.load(LAND) as f:
        s, p, v = [f[k] for k in ("s", "p", "v")]
    d = development()[0]
    x = at(z, 32)[s]
    a = at(z, 24)[s]
    live = x[:, :, 5] > 0
    q, w = np.where(live & (np.arange(10) // 5 == v[:, None] // 5))
    i = p[q]
    j = v[q]
    t = z["t"][s]
    meta = d.iloc[z["r"][s]].reset_index(drop=True)
    meta["seconds"] = (t + 32 - z["start"][s]) / 64
    fog = clouds(meta)
    end = np.minimum(z["remaining"][s], z["plant"][s] - t - 1)
    assert (end >= 32).all()
    count = events(z)
    clock = (100 * z["r"][s, None].astype(np.int64) + np.arange(10)) * 10**7 + t[:, None]
    future = np.zeros((len(q), 2, 8), bool)
    moves = np.zeros((len(q), 5, 3, 5), bool)
    delta = x[:, :, :3] - a[:, :, :3]
    delta[:, :, 2] = 0

    def norm(h):
        return np.linalg.norm(h, axis=-1, keepdims=True)

    delta *= np.minimum(1, 32 / norm(delta).clip(1))
    past = a[:, :, :3] - at(z, 16)[s, :, :3]
    past[:, :, 2] = 0
    past = past / norm(past).clip(0.01) * norm(delta)
    slot = np.arange(10)
    dist = np.linalg.norm(x[:, :, None, :3] - x[:, None, :, :3], axis=3)
    eligible = (slot[:, None] // 5 == slot // 5) & (slot[:, None] != slot) & live[:, None, :]
    nearest = np.where(eligible, dist, np.inf).argmin(2)
    wrong = delta[np.arange(len(x))[:, None], nearest]
    wrong = np.where(eligible.any(2)[:, :, None], wrong / norm(wrong).clip(0.01) * norm(delta), 0)
    rows = []
    for name, ids in meta.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        idx = np.flatnonzero(np.isin(q, ids))
        b = q[idx]
        u, l = w[idx], i[idx]
        src, dst = x[b, u], x[b, l]
        now = cast(scene, fog, b, src, dst)
        np.testing.assert_array_equal(now, z["view"][s[b], 7, u, l])
        for m, (ds, dt) in enumerate(((delta, delta), (-delta, -delta), (wrong, delta), (delta, wrong), (past, past))):
            for k, step in enumerate((1, 2, 4)):
                c, e = src.copy(), dst.copy()
                c[:, :3] += step * ds[b, u]
                e[:, :3] += step * dt[b, l]
                ok = clear(scene, eye(src), eye(c))
                ok2 = clear(scene, eye(dst), eye(e))
                moves[idx, m, k] = np.c_[
                    ok & cast(scene, fog, b, c, dst),
                    ok2 & cast(scene, fog, b, src, e),
                    ok & ok2 & cast(scene, fog, b, c, e),
                    ~ok,
                    ~ok2,
                ]
        for k, h in enumerate((48, 64)):
            later = at(z, h)[s]
            ang = degrees(later)
            up = (count("dead", 32, h, clock) == 0) & (later[:, :, 5] > 0) & (end[:, None] >= h)
            active = up[b, u] & up[b, l]
            future[idx, k, 0] = active
            future[idx, k, 1] = up[b, j[idx]]
            keep = idx[active]
            r = q[keep]
            c, e = later[r, w[keep]], later[r, i[keep]]
            smoke = clouds(meta.assign(seconds=meta.seconds + (h - 32) / 64))
            actual = cast(scene, smoke, r, c, e)
            fixed = cast(scene, fog, r, c, e)
            own = cast(scene, fog, r, c, dst[active])
            other = cast(scene, fog, r, src[active], e)
            aimed = (ang[r, w[keep], i[keep]] <= 15) & (c[:, 14] <= 0)
            threat = (ang[r, i[keep], w[keep]] <= 15) & (e[:, 14] <= 0) & cast(scene, smoke, r, e, c)
            future[keep, k, 2:] = np.c_[actual, fixed, own, other, aimed & actual, threat]
        rows.append(
            dict(
                map=name,
                n=len(idx),
                anchor=(u == j[idx]).sum(),
                blocked=(~now).sum(),
                open48=(~now & future[idx, 0, 2]).sum(),
                open64=(~now & future[idx, 1, 2]).sum(),
            )
        )
        del mesh, scene, tri
        print(rows[-1], flush=True)
    np.savez(FILE, s=s, p=p, v=v, q=q, w=w, moves=moves, future=future, peers=eligible.any(2))
    pd.DataFrame(rows).to_csv(OUT / "crocoitetakeray.csv", index=False)


if __name__ == "__main__":
    main()
