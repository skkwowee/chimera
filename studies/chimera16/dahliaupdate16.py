"""Dahlia. Refresh the graph one quarter second after a gun kill.

Require the same live roster as at the kill, a running round and no
death through tick 16. Preserve the original endpoint at tick 128.
Early covers 17..79. Delayed requires at least 64 ticks of lead from
the new forecast. Every model gets current health, equipment fields and
plant status. Active weapon class, helmet and bilateral route probes
are from the kill. Stale holds the player poses and geometry from the
kill, sharing the updated action packets with Fresh. Freeze removes
recent motion and change of sight but keeps current geometry. Prior
replaces all action packets with their immediate pre-update versions.
No label or pose after the new forecast enters features.
"""

import numpy as np
from dahliagrid16 import grid
from dahlianet16 import OUT, inputs, load, observations, run
from salalbank16 import geometry

MAIN = ("fresh", "stale", "freeze")
TEST = ("prior", "nosound", "wrong", "team", "parallel", "swap")
CACHE = OUT / "dahliaframe-local.npz"


def path(s, key):
    return OUT / f"dahliaupdate-{s}-{key}-local.npz"


def update():
    z = load()
    x = grid(z)[:, [3, 5]]
    standing = x[:, 1, :, 5] > 0
    keep = z["active"] & (z["remaining"] > 16) & (z["lost"].min(1) > 16) & (z["lag"][:, 1] > 16)
    valid = keep & (standing == z["live"]).all(1)
    print("update", keep.sum(), valid.sum(), flush=True)
    assert np.all(z["when"][valid] > 16)
    if not CACHE.exists():
        h = geometry(z["frame"], x[:, 1:], np.arange(len(x)), z["seconds"][:, None] + 0.25)
        np.savez(CACHE, kills=z["kills"], h=h)
    with np.load(CACHE) as f:
        np.testing.assert_array_equal(f["kills"], z["kills"])
        h = f["h"]
    before = z["x"].copy()
    before[:, 1, :, 5:] = x[:, 1, :, 5:]
    v = dict(
        z,
        active=valid,
        tick=z["tick"] + 16,
        seconds=z["seconds"] + 0.25,
        x=x,
        geom=np.concatenate([z["geom"][:, 1:], h], axis=1),
        original=z["geom"],
        before=before,
        prior=z["packets"],
        prior_damage=z["damage"],
    )
    observations(v, 112)
    np.testing.assert_array_equal(
        v["lag"][valid, 1:], np.where(z["lag"][valid, 1:] <= 128, z["lag"][valid, 1:] - 16, 129)
    )
    return v


def make(z, key):
    if key == "stale":
        z = dict(z, x=z["before"], geom=z["original"])
    if key == "freeze":
        z = dict(z, x=z["x"][:, [1, 1]], geom=z["geom"][:, [1, 1]])
    if key == "prior":
        z = dict(z, packets=z["prior"], damage=z["prior_damage"])
    return inputs(z, key)


if __name__ == "__main__":
    run(update, MAIN, TEST, path, make)
