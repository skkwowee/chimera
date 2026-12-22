"""Jadeite. Reconstruct four samples of each living opposing sightline.

Use the existing development injury grid. Select the most recent
eligible past or current injury row covering the reading at an
eight-tick offset. Require offset at most 40 so samples at +8, +16,
+24 are scheduled in the same row. No future hit, survival or
preplant duration requirement. All future fields are labels. Count
a sample as closed if the round has ended or either player has died.
An opening needs a clear unflashed ray within 45 degrees to head,
chest or shoulder. No weapon clock in this label. As a check,
reconstruct the original rays before computing future outcomes.
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd
from aegirinescore16 import OUT, bank, development, read
from enstatitefan16 import CACHE, local, reverse, side
from hausmannitebank16 import history
from jadeitepress16 import sampled
from pyrolusitecue16 import TriangleMesh, clear, clouds, eye, norm, obscured, rtcore_scene, vectors
from riebeckiteready16 import loadkit

FILE = CACHE / "jadeiterays-views-local.npz"
DT = np.array([0, 8, 16, 24])


def source(z):
    h = history()
    off = h["off"]
    i, j = np.where((off[None, :] >= 0) & (off[None, :] <= 64) & (h["remaining"][:, None] > off))
    keys = h["r"][i] * 10**7 + h["tick"][i] + off[j]
    order = np.lexsort((off[j], keys))
    q = z["r"] * 10**7 + z["tick"]
    t = order[np.searchsorted(keys[order], q)]
    np.testing.assert_array_equal(keys[t], q)
    row = i[t]
    lag = off[j[t]]
    np.testing.assert_array_equal(h["x"][row, j[t]], z["state"])
    use = lag <= 40
    pos = lag[use, None] + DT
    k = np.searchsorted(off, pos)
    np.testing.assert_array_equal(off[k], pos)
    a = row[use]
    r = z["r"][use]
    tick = z["tick"][use, None] + DT
    key = r[:, None] * 10**7 + tick
    _, take, inv = np.unique(key.ravel(), return_index=True, return_inverse=True)
    x = h["x"][a[take // 4], k.ravel()[take]]
    frame = development()[0].iloc[r[take // 4]].reset_index(drop=True)
    frame["seconds"] = (tick.ravel()[take] - h["start"][a[take // 4]]) / 64
    return use, x, frame, inv.reshape(-1, 4)


def screen(x, frame):
    head = eye(x)
    chest = x[:, :, :3].copy()
    chest[..., 2] += 45 - 14 * x[:, :, 11]
    smoke = clouds(frame)
    live = x[:, :, 5] > 0
    ok = (
        live[:, :, None]
        & live[:, None, :]
        & (np.arange(10)[:, None] // 5 != np.arange(10) // 5)
        & (x[:, :, 14, None] <= 0)
    )
    y = np.zeros_like(ok)
    for name, idx in frame.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        a, i, j = np.where(ok[idx])
        row = idx[a]
        o = head[row, i]
        c = chest[row, j]
        forward = vectors(x[row, i])
        delta = c - o
        perp = np.c_[-delta[:, 1], delta[:, 0], np.zeros(len(c), "f")]
        perp *= 12 / norm(perp).clip(1)[:, None]
        for t, v in enumerate((head[row, j], c, c + perp, c - perp)):
            rel = v - o
            active = ((rel * forward).sum(1) / norm(rel).clip(1)) >= np.cos(np.pi / 4)
            b = np.flatnonzero(active)
            good = clear(scene, o[b], v[b]) & ~obscured(smoke, row[b], o[b], v[b])
            if t >= 2:
                good &= clear(scene, c[b], v[b])
            p = b[good]
            y[row[p], j[p], i[p]] = True
        del mesh, scene, tri
    return y


def run():
    start = time.monotonic()
    z = read()
    use, x, frame, idx = source(z)
    print(len(x), use.sum(), flush=True)
    ray = screen(x, frame)
    slots = local(z)[use]
    opp = (np.arange(10) < 5)[:, None] * 5 + np.arange(5)
    dest = slots[:, opp]
    y = ray[idx[:, None, None, :], slots[:, :, None, None], dest[:, :, :, None]]
    b = bank(z)
    current = reverse((side(b["base"], 29, 55) >= np.exp(-45 / 12)) & (side(b["base"], 11, 37) == 0))
    np.testing.assert_array_equal(y[..., 0], current[use])
    valid = np.concatenate([b["possible"], b["possible"].transpose(0, 2, 1)], 1)
    assert not y[~valid[use]].any()
    result = np.zeros((*valid.shape, 4), bool)
    result[use] = y
    save = {k: z[k] for k in ("r", "tick", "dt", "killer")}
    np.savez(FILE, **save, use=use, y=result)
    m = use & (z["dt"] == 16)
    kit = loadkit(z)
    v = sampled(z, b, kit, "angle")[m]
    light = (v[..., 3] >= np.exp(-45 / 12)) & reverse(side(b["base"], 11, 37) == 0)[m, ..., None]
    rows = []
    for tag, h in (("live", valid[m]), ("open", result[m, ..., 0]), ("blocked", valid[m] & ~result[m, ..., 0])):
        for step in (1, 3):
            actual = result[m, ..., step]
            for key, pred in (("now", light[..., 0]), ("motion", light[..., 1 if step == 1 else 2])):
                rows.append(
                    dict(
                        sample=tag,
                        ticks=step * 8,
                        model=key,
                        n=h.sum(),
                        positive=(h & actual).sum(),
                        calls=(h & pred).sum(),
                        hits=(h & pred & actual).sum(),
                        false=(h & pred & ~actual).sum(),
                        miss=(h & ~pred & actual).sum(),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "jadeiterays.csv", index=False)
    print(df.to_string(index=False))
    print("sec", time.monotonic() - start, flush=True)


if __name__ == "__main__":
    run()
