"""Spectator geometry at latest CT shot. No bullet impacts or perception labels.
Compare smoke before first static surface within 2000 units to yaw rotations.
Enemy torsos interpolated between replay samples through the cutoff.
"""

import numpy as np
import pandas as pd
from forkangle16 import Angles
from formcontext16 import contexts
from formfire16 import groups
from history16 import OUT, development, load_forecasts
from order16 import weights
from risknav16 import centers
from sight16 import clear


def intersects(start, delta, clouds):
    ans = np.zeros(delta.shape[:2], bool)
    scale = np.array([144, 144, 100])
    for k, c in enumerate(clouds):
        if not c:
            continue
        off = (np.array(c)[:, None, :] + [0, 0, 60] - start[k]) / scale
        ray = delta[k] / scale
        t = ((off * ray).sum(-1) / (ray**2).sum(-1).clip(min=1e-10)).clip(0, 1)
        ans[k] = (((off - t[..., None] * ray) ** 2).sum(-1) <= 1).any(0)
    return ans


def main():
    d = load_forecasts()[0]
    h = development()[1]
    active, axes = contexts(d, h)
    r = np.flatnonzero(active & (axes["living_fire_05s"] == "CT"))
    r = r[groups(h, r, axes)["early_no_loss_no_sight"]]
    assert len(r) == 251
    age = np.load(OUT / "fireclock-local.npz")["age"][r]
    j = np.where((age >= 0) & (h[r, -1, :, 5] > 0), age, 999).argmin(1)
    lag = age[np.arange(len(r)), j]
    raw = np.load(OUT / "bulletpose-local.npy", mmap_mode="r")[r, j]
    ok = raw[:, 0] == lag + 1
    print("matched", ok.sum(), len(ok))
    r, lag, a = r[ok], lag[ok], raw[ok]
    shot = d.iloc[r].copy()
    shot["seconds"] = shot.seconds - lag / 64
    clouds = centers(shot, None)
    z = np.load(OUT / "poseprior-local.npy", mmap_mode="r")
    p = 16 - lag // 8
    frac = (lag % 8 / 8)[:, None, None]
    enemy = z[r, p, :5, :3] * (1 - frac) + z[r, p - 1, :5, :3] * frac
    enemy[:, :, 2] += 45
    live = h[r, -1, :5, 5] > 0
    start = a[:, 1:4].copy()
    pitch = np.deg2rad(a[:, 4, None])
    yaw = np.deg2rad(a[:, 5, None] + [0, -30, 30])
    aim = np.stack([np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), -np.sin(pitch) * np.ones_like(yaw)], -1)
    length = np.zeros(yaw.shape)
    openray = np.zeros_like(live)
    for name, ix in shot.groupby("map").indices.items():
        mesh = Angles(name, None)
        origins = np.repeat(start[ix], 3, axis=0)
        dist = mesh.scene.run(origins, aim[ix].reshape(-1, 3).astype("f"), query="DISTANCE")
        length[ix] = dist.reshape(-1, 3).clip(0, 2000)
        openray[ix] = clear(mesh.scene, np.repeat(start[ix], 5, axis=0), enemy[ix].reshape(-1, 3)).reshape(-1, 5)
    delta = enemy - start[:, None]
    cosine = (delta * aim[:, :1]).sum(-1) / np.linalg.norm(delta, axis=-1).clip(min=1)
    aligned = live & (cosine >= np.cos(np.deg2rad(5)))
    smoked = intersects(start, delta, clouds)
    direct = (aligned & openray & ~smoked).any(1)
    hits = intersects(start, aim * length[..., None], clouds)
    inside = intersects(start, aim[:, :1] * 0, clouds)[:, 0]
    assert np.all(hits[inside])
    bands = np.select(
        [direct, inside, hits[:, 0], aligned.any(1)],
        ["open_aligned", "inside_smoke", "aim_smoke", "other_aligned"],
        default="remaining",
    )
    y = d.win.to_numpy()[r]
    w = weights(d)[r]
    pred = np.load(OUT / "territorymix-maps-local.npz")["incumbent"][r]
    rows = []
    for label, sel in [("all", np.ones(len(r), bool)), ("outside", ~inside)] + [
        (b, bands == b) for b in np.unique(bands)
    ]:
        u = w[sel] / w[sel].sum()
        rows.append(
            dict(
                group=label,
                windows=sel.sum(),
                series=shot.series.iloc[sel].nunique(),
                aligned=aligned[sel].any(1).sum(),
                open_aligned=direct[sel].sum(),
                smoke=hits[sel, 0].sum(),
                rotated_mean=hits[sel, 1:].sum() / 2,
                t_win=u @ y[sel],
                forecast=u @ pred[sel],
            )
        )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "formshot.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
