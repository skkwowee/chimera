"""Replay-only attribution. At first sampled line re-run rays freezing
either endpoint at its update position. Hold smoke at the label clock.
These are geometric sufficiency checks, never claims about intent."""

from pathlib import Path

import numpy as np
import pandas as pd
from crocoiterescuenet16 import targets
from crocoitewhonet16 import at, development, layout, sample
from crocoitewhorays16 import TriangleMesh, clear, clouds, eye, m, obscured, rtcore_scene
from crocoitewhowindow16 import FILE as WINDOW


def main():
    d = development()[0]
    z = sample()
    b, r, u, xx, w, slot, take, unique, pos, group, ids, pack, masks = layout(z)
    y = targets(z, w, slot)
    ix = np.flatnonzero(masks["hidden"] & (y[:, 8] > 0))
    with np.load(WINDOW) as f:
        lag = f["first"][ix]
    q = w[ix]
    meta = d.iloc[z["r"][q]].reset_index(drop=True)
    meta["seconds"] = (z["t"][q] + lag - z["start"][q]) / 64
    fog = clouds(meta)
    now = at(z, 16)[q]
    after = z["x"][q, np.searchsorted(z["off"], lag)]
    rays = np.zeros((len(ix), 4), bool)
    for name, j in meta.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        for k in range(4):
            start = eye(after if k & 1 else now)[j, slot[ix[j]]]
            target = after if k & 2 else now
            enemy = z["i"][q[j]]
            head = eye(target)[j, enemy]
            body = target[j, enemy, :3].copy()
            body[:, 2] += 45 - 14 * target[j, enemy, 11]
            for end in (head, body):
                rays[j, k] |= clear(scene, start, end) & ~obscured(fog, j, start, end)
        del mesh, scene, tri
    assert rays[:, 3].all()
    code = np.where(rays[:, 0], 4, rays[:, 1].astype(int) + 2 * rays[:, 2])
    rows = []
    for scope, sel in dict(all=ix >= 0, opening=masks["opening"][ix]).items():
        for when, mask in dict(before=y[ix, 2] > 0, late=y[ix, 3] > 0).items():
            for k, name in enumerate(("combined", "ally", "shooter", "either", "frozen")):
                a = sel & mask & (code == k)
                v = y[ix[a]]
                rows.append(
                    dict(
                        scope=scope,
                        when=when,
                        design=name,
                        n=len(v),
                        aim=v[:, 5].sum(),
                        reply=v[:, 7].sum(),
                        trade=v[:, 1].sum(),
                        median=np.median(lag[a] - 16) / 64 if a.any() else np.nan,
                    )
                )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiterescuefreeze.csv", index=False)


if __name__ == "__main__":
    main()
