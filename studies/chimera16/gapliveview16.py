"""Estimate opposing sight and step range around the first observed kill.

All samples lie on or before that death. Use static mesh rays, replay
scope and yaw, a segment through a smoke ellipsoid, and a conservative
flash-duration estimate. Approximate a listener's position at emission by
linear interpolation within the eighth-second bin. Neither sight nor hearing
is observed directly. Only latest step per emitter per bin is retained.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from perception16 import frame
from sight16 import TriangleMesh, clear, rtcore_scene
from smokerays16 import render


def flash_estimate(raw, lags):
    age = np.zeros_like(raw[:, 0])
    old = np.zeros_like(age)
    result = []
    for k, now in enumerate(raw.transpose(1, 0, 2)):
        dt = (lags[k - 1] - lags[k]) / 64 if k else 0.0
        age = np.where((old == now) & (now > 0), age + dt, 0.0)
        result.append(np.maximum(0, now - age))
        old = now
    return np.stack(result, axis=1)


def views(d, x):
    live = x[..., 5] > 0
    wall = np.zeros((*live.shape, 10), bool)
    for name, ix in d.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        ok = live[ix]
        r, t, i, j = np.where(
            ok[:, :, :, None] & ok[:, :, None, :] & (np.arange(10)[:, None] // 5 != np.arange(10) // 5)
        )
        origin = x[ix[r], t, i, :3].copy()
        origin[:, 2] += 64 - 18 * x[ix[r], t, i, 11]
        torso = x[ix[r], t, j, :3].copy()
        head = torso.copy()
        torso[:, 2] += 45 - 14 * x[ix[r], t, j, 11]
        head[:, 2] += 64 - 18 * x[ix[r], t, j, 11]
        delta = torso - origin
        width = np.c_[-delta[:, 1], delta[:, 0], np.zeros(len(r), dtype="f")]
        width *= 12 / np.linalg.norm(width, axis=1, keepdims=True).clip(min=1)
        wall[ix[r], t, i, j] = np.logical_or.reduce(
            [clear(scene, origin, u) for u in (torso, head, torso - width, torso + width)]
        )
        del mesh, scene, tri
    view = np.stack([frame(x[:, k], x[:, k, :, 10] > 0)[1] for k in range(x.shape[1])], 1)
    return wall, wall & view


def screens(d, x, ticks, lags):
    smoke = np.zeros((*x.shape[:3], 10), bool)
    for (series, demo), ix in d.groupby(["series", "demo"]).indices.items():
        key = (str(series) + "/" + demo).replace("/", "_")
        with np.load(OUT / "smokecenters_local" / (key + ".npz")) as f:
            table = {k: f[k] for k in ("rounds", "start", "end")}
        start = table["rounds"][d.iloc[ix]["round"].to_numpy() - 1, 0]
        # render expects half-second-spaced columns. Offset four passes.
        for p in range(4):
            cols = np.arange(p, len(lags), 4)
            assert (np.diff(lags[cols]) == -32).all()
            sub = d.iloc[ix].assign(seconds=(ticks[ix] - start - lags[cols[-1]]) / 64)
            smoke[ix, p::4] = render(sub, x[ix, p::4], table) > 0
    return smoke


def steps(x, ev):
    age = ev[..., 1]
    logged = ev[..., 0] > 0
    fraction = age - np.arange(7, -1, -1)[None, :, None] * 8
    assert ((fraction[logged] >= 0) & (fraction[logged] < 8)).all()
    base = x[:, :-1, None, :, :3]
    next_pos = x[:, 1:, None, :, :3]
    loc = next_pos + (base - next_pos) * fraction[..., None, None] / 8
    dist = np.linalg.norm(loc - ev[:, :, :, None, 3:6], axis=-1)
    rival = np.arange(10)[:, None] // 5 != np.arange(10) // 5
    live = x[..., 5] > 0
    legal = live[:, :-1, :, None] & live[:, :-1, None, :] & live[:, 1:, None, :]
    return logged[..., None] & legal & rival & (dist <= ev[..., None, 2])


def main():
    full, h, _, _ = development()
    n = len(load_forecasts()[0])
    with np.load(OUT / "gaplivecache-local.npz") as f:
        r, lags, raw, fire, ev, tick = [f[k] for k in ("r", "lags", "x", "fire", "steps", "tick")]
    d = full.iloc[r].reset_index(drop=True)
    cols = np.flatnonzero((lags <= 64) & (lags % 8 == 0))
    np.testing.assert_array_equal(lags[cols], np.arange(64, -1, -8))
    x = raw[:, cols]
    flash = flash_estimate(raw[..., 14], lags)[:, cols]
    wall, view = views(d, x)
    smoke = screens(d, x, tick, lags[cols])
    potential = view & ~smoke & (flash[..., None] <= 0)
    heard = steps(x, ev)
    # A missing stream is unknown. Check for step records across each demo.
    available = pd.Series(ev[..., 0].sum((1, 2))).groupby([d.series, d.demo]).transform("sum").to_numpy() > 0
    assert not (potential & (~wall | smoke)).any()
    np.savez_compressed(
        OUT / "gapliveview-local.npz",
        r=r,
        lags=lags[cols],
        wall=wall,
        view=view,
        smoke=smoke,
        flash=flash,
        possible=potential,
        step=heard,
        available=available,
    )
    rows = []
    prior = h[r, -1, :, 5] > 0
    for group, mask in {"scored": r < n, "extra": r >= n}.items():
        for k, lag in enumerate(lags[cols]):
            live = x[mask, k, :, 5] > 0
            rows.append(
                dict(
                    group=group,
                    lag=lag,
                    n=mask.sum(),
                    step_coverage=available[mask].sum(),
                    alive=live.sum(),
                    lost_since_anchor=(prior[mask] & ~live).sum(),
                    wall=wall[mask, k].sum(),
                    view=view[mask, k].sum(),
                    smoke=(view[mask, k] & smoke[mask, k]).sum(),
                    flash=((flash[mask, k] > 0) & live).sum(),
                    possible=potential[mask, k].sum(),
                    step=(heard[mask, k - 1].sum() if k else None),
                    shots=fire[mask, k - 1].sum() if k else None,
                )
            )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gapliveview.csv", index=False)
    print(out.query("lag==0").to_string(index=False))


if __name__ == "__main__":
    main()
