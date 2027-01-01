"""Update pose, shots and victim obstruction at the first damage clock."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from recoverfield16 import degrees, rays
from worldrelaypeekrespond16 import OUT, rotate, run


def refresh(d, i, j, lead, live, log, actual, b, z):
    n = len(d)
    r = np.arange(n)[:, None]
    offset = lead // 8 * 8
    assert ((lead - offset >= 0) & (lead - offset < 8)).all()
    x = np.empty((n, 10, 15), np.float32)
    for (series, demo), g in d.groupby(["series", "demo"]):
        ids = g.row.to_numpy()
        with np.load(Path(os.environ["BRAUNITE_CACHE"]) / "crocoitefeed" / f"{series}_{demo}.npz") as data:
            np.testing.assert_array_equal(data["t"][ids], g.tick)
            x[g.index] = data["x"][ids, 4 + offset[g.index] // 8]
    print("age histogram", np.bincount(lead - offset))
    assert ((x[:, :, 5] > 0) | ~live).all()
    wall, smoke = rays(d, x, d.age.to_numpy() + offset / 64)
    clear = wall & ~smoke & (x[:, :, 14, None] < 0.1)
    aim = np.exp(-degrees(x) / 20)
    shots = np.zeros((2, n, 10))
    for u, row in enumerate(d.itertuples()):
        lo, hi = np.searchsorted(log[:, 0], [row.key, row.key + 1])
        _, tick, actor, _, gun, kind, _ = log[lo:hi].T
        lag = row.tick + lead[u] - tick
        good = (gun == 1) & (kind == 2) & (actor >= 0) & (actor < 10) & (lag < 16)
        for h in [0, 1]:
            use = good & (lag >= h)
            np.maximum.at(shots[h, u], actor[use].astype(int), np.exp(-lag[use] / 8))

    def cues(u, w, h):
        geometry = []
        fire = []
        for a, c in [(u, w), (w, u)]:
            visible = clear[r, a, c]
            align = aim[r, a, c]
            geometry.extend([visible, align, visible * align])
            fire.append(shots[h][r, a])
        eye = x[r, u, :3].copy()
        eye[:, :, 2] += 64 - 18 * x[r, u, 11]
        end = x[r, w, :3].copy()
        end[:, :, 2] += 45 - 14 * x[r, w, 11]
        ray = end - eye
        body = x[r, b[:, None], :3]
        t = ((body - eye)[:, :, :2] * ray[:, :, :2]).sum(2) / (ray[:, :, :2] ** 2).sum(2).clip(min=1)
        diff = eye + t[:, :, None] * ray - body
        blocks = (
            (t > 0)
            & (t < 1)
            & (np.linalg.norm(diff[:, :, :2], axis=2) <= 16)
            & (diff[:, :, 2] > 0)
            & (diff[:, :, 2] < 72 - 18 * x[r, b[:, None], 11])
        )
        helper = actual[1] & live[r, b[:, None]]
        lane = [helper * geometry[0], helper * geometry[2], helper * geometry[0] * blocks]
        return geometry, fire, lane

    def add(cols):
        extra = np.pad(np.stack(cols, 2), ((0, 0), (0, 1), (0, 0)))
        return np.concatenate([z[:, :, :-2], extra, z[:, :, -2:]], 2)

    g, f, l = cues(i, j, 0)
    print("clear helper candidates, aligned with victim", l[0].sum(), l[2].sum())
    peer = rotate(live)
    return dict(
        role=z,
        geometry=add(g),
        fire=add(f),
        both=add(g + f),
        full=add(g + f + l),
        prior=add(g + cues(i, j, 1)[1] + l),
        swap=add([v for group in cues(peer[r, i], peer[r, j], 0) for v in group]),
    )


if __name__ == "__main__":
    run(refresh, "full", ("role", "geometry", "fire", "both", "prior", "swap"), "worldrelaypeekrefresh16")
    old = pd.read_csv(Path(__file__).parent / "development/worldrelaypeekrespond16_scores.csv")
    new = pd.read_csv(OUT / "worldrelaypeekrefresh16_scores.csv")
    np.testing.assert_allclose(new.query("ref=='role'").baseline, old.query("ref=='side'").brier, atol=1e-7)
