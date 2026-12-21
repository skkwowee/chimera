"""Sight estimates and distances at the live detonation timestamp.

Player rays account for static geometry plus a separate smoke indicator.
The flash ray only tests a static wall. Angles and rays describe the demo
state and cannot establish what anyone saw or anticipated.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from competition16 import degrees
from history16 import OUT, development, load_forecasts
from recoverfield16 import rays
from sight16 import TriangleMesh, clear, rtcore_scene
from tossvalue16 import paths


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    with np.load(OUT / "popgrid-local.npz") as z:
        r, tick, clock, xyz, x = [z[k] for k in ("r", "tick", "clock", "xyz", "x")]
        np.testing.assert_array_equal(z["offsets"][:5], [-64, -32, -16, -1, 0])
        assert z["present"][:, 3:5].all()
    df = d.iloc[r].reset_index(drop=True)
    now = x[:, 4]
    wall, smoke = rays(df, now, clock)
    angle = degrees(now)
    eye = now[:, :, :3].copy()
    eye[:, :, 2] += 64 - 18 * now[:, :, 11]
    delta = xyz[:, None] - eye
    yaw, pitch = np.deg2rad(now[..., 3:5]).transpose(2, 0, 1)
    forward = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], -1)
    dot = (delta * forward).sum(-1) / np.linalg.norm(delta, axis=2).clip(min=1)
    angle_flash = np.rad2deg(np.arccos(dot.clip(-1, 1)))
    clear_flash = np.zeros_like(angle_flash, bool)
    for name, ix in df.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        clear_flash[ix] = clear(scene, eye[ix].reshape(-1, 3), np.repeat(xyz[ix], 10, axis=0)).reshape(-1, 10)
        del mesh, scene, tri
    pos = x[:, [0, 4], :, :3].copy()
    pos[:, 0] = np.where((x[:, 0, :, 5] > 0)[..., None], pos[:, 0], pos[:, 1])
    route = paths(d, r, pos).astype("f")
    np.savez_compressed(
        OUT / "popfield-local.npz",
        r=r,
        tick=tick,
        wall=wall,
        smoke=smoke,
        angle=angle,
        angle_flash=angle_flash,
        clear_flash=clear_flash,
        route=route,
    )
    rows = []
    for split, work in (("core", r < n), ("extra", r >= n)):
        for direct in (False, True):
            for lo, hi in ((0, 30), (30, 90), (90, 135), (135, 181)):
                ok = (
                    work[:, None]
                    & (clear_flash == direct)
                    & (angle_flash >= lo)
                    & (angle_flash < hi)
                    & (x[:, 3, :, 14] == 0)
                )
                f = now[:, :, 14][ok]
                rows.append(
                    dict(
                        split=split,
                        ray=int(direct),
                        lo=lo,
                        hi=hi,
                        players=len(f),
                        onsets=(f > 0).sum(),
                        duration_when_positive=f[f > 0].mean() if (f > 0).any() else np.nan,
                    )
                )
    report = pd.DataFrame(rows)
    report.to_csv(OUT / "popfield.csv", index=False)
    print(report.to_string(index=False))


if __name__ == "__main__":
    main()
