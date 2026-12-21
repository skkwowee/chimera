"""Replay geometry at carrier death. Never read a later pickup here.

Estimate access to the last living carrier pose. This is a marker, not
a measurement of the C4 after the drop. Cast static rays to a torso and
head at that marker and to actual opponents. Exclude a smoke ellipsoid
on the torso line; no flash, audibility or perception is inferred. Keep
asymmetric navigation and straight-line distances for controls.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from competition16 import degrees
from gaprecovery16 import geometry
from history16 import OUT, development, load_forecasts
from sight16 import TriangleMesh, clear, rtcore_scene
from smokerays16 import render


def rays(d, x, clock):
    n = len(x)
    vis = np.zeros((n, 10, 10), bool)
    screen = np.zeros_like(vis)
    for name, ix in d.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        live = x[ix, :, 5] > 0
        a, i, j = np.where(live[:, :, None] & live[:, None, :] & ~np.eye(10, dtype=bool))
        r = ix[a]
        start = x[r, i, :3].copy()
        start[:, 2] += 64 - 18 * x[r, i, 11]
        torso = x[r, j, :3].copy()
        torso[:, 2] += 45 - 14 * x[r, j, 11]
        head = x[r, j, :3].copy()
        head[:, 2] += 64 - 18 * x[r, j, 11]
        vis[r, i, j] = clear(scene, start, torso) | clear(scene, start, head)
        del mesh, scene, tri
    for (series, demo), ix in d.groupby(["series", "demo"]).indices.items():
        with np.load(OUT / "smokecenters_local" / f"{series}_{demo}.npz") as z:
            frame = d.iloc[ix].assign(seconds=clock[ix])
            screen[ix] = render(frame, x[ix, None], z)[:, 0] > 0
    return vis, screen


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    with np.load(OUT / "recovergrid-local.npz") as z:
        assert "partial" not in z.files
        np.testing.assert_array_equal(z["lags"], [64, 32, 1, 0])
        r, tick, clock, who, x = [z[k] for k in ["r", "tick", "clock", "who", "x"]]
    idx = np.arange(len(r))
    live = x[:, -1, :, 5] > 0
    assert not live[idx, who].any() and (x[idx, -2, who, 5] > 0).all()
    assert live[:, :5].any(1).all() and live[:, 5:].any(1).all()
    poses = x[..., :3].copy()
    # If a historical pose is missing, do not impute movement.
    for k in range(3):
        absent = live & (x[:, k, :, 5] <= 0)
        poses[:, k][absent] = poses[:, -1][absent]
    marker = x[idx, -2, who, :3]
    line, route, site = geometry(d, r, poses, marker)
    synthetic = x[:, -1].copy()
    synthetic[idx, who] = x[idx, -2, who]
    wall, smoke = rays(d.iloc[r].reset_index(drop=True), synthetic, clock)
    angle = degrees(synthetic)
    visible = wall & ~smoke
    assert np.isfinite(angle).all()
    close = visible[idx, :, who] & live
    rows = []
    for split, ok in [("core", r < n), ("extra", r >= n)]:
        t = live[ok, :5]
        m = np.where(t, route[ok, -1, :5], np.inf)
        l = np.where(t, line[ok, -1, :5], np.inf)
        rows.append(
            dict(
                split=split,
                events=ok.sum(),
                players=live[ok].sum(),
                choices=(t.sum(1) >= 2).sum(),
                route_nearest=m.min(1).mean(),
                line_nearest=l.min(1).mean(),
                changed=(m.argmin(1) != l.argmin(1)).sum(),
                open_T=close[ok, :5].any(1).sum(),
                open_CT=close[ok, 5:].any(1).sum(),
                screened=(smoke[idx, :, who] & wall[idx, :, who] & live)[ok].any(1).sum(),
                missing_past=(live[ok, None] & (x[ok, :-1, :, 5] <= 0)).sum(),
            )
        )
    np.savez_compressed(
        OUT / "recoverfield-local.npz",
        r=r,
        tick=tick,
        poses=poses,
        site=site,
        line=line,
        route=route,
        wall=wall,
        smoke=smoke,
        angle=angle,
        live=live,
        marker=marker,
    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "recoverfield.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
