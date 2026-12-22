"""Anorthite. Which reciprocal signals help predict the next exchange?

Retain axinite’s outgoing dynamic representation at matched width.
Mirror includes opponent aim at the actor, estimates of sight and
recent incoming damage on this exact pair. Assign instead the next
living opponent's reports, or cycle among the actor's own teammates.
Timing controls affect only reciprocal features. All ten player
representations, the casualty graph and other training tasks stay.
Development spectator use only.
"""

import time

import numpy as np
import torch
from axinitenet16 import CACHE, SEEDS, SPLITS, features, fit, load, targets, tensor, transfer
from axinitepair16 import J
from ilmeniteten16 import indices

MAIN = ("mirror", "companion", "rival", "other", "lagged")
TEST = ("damageonly", "noincoming", "sightonly", "aimonly", "current", "noevent", "motion", "silent", "wrong", "solo")


def path(s, k):
    return CACHE / f"anorthitenet-{s}-{k}-local.npz"


def pair(z, key):
    p = z["edge"]
    e = p.copy()
    drop = [4, 17, 18, 19, 20, 21, 22]
    back = p.reshape(-1, 2, 5, 5, 25)[:, ::-1].transpose(0, 1, 3, 2, 4).reshape(p.shape)
    val = back[..., [0, 2, 13, 14, 16, 23, 24]].copy()
    if key == "companion":
        val[:] = 0
    if key == "rival":
        ix = indices(z["ten_live"])[:, J] % 5
        val = np.take_along_axis(val, ix[..., None], axis=2)
    if key == "other":
        ix = indices(z["ten_live"])
        val = val[np.arange(len(ix))[:, None], ix]
    if key == "damageonly":
        val[..., :5] = 0
    if key == "noincoming":
        val[..., 5:] = 0
    if key == "sightonly":
        val[..., [0, 1, 3, 4, 5, 6]] = 0
    if key == "aimonly":
        val[..., 2:] = 0
    if key in ("current", "lagged"):
        val[..., :5] = 0
        val[..., [0, 2, 3]] = back[..., [0, 13, 14] if key == "current" else [2, 15, 16]]
    e[..., drop] = val
    return tensor(e.astype("f"))


def run():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = transfer(load())
    m = z["age"] == 32
    args = (
        tensor(z["valid"]),
        tensor(z["edge_y"].astype("f")),
        tensor(z["graph"]),
        tensor(z["ten_live"]),
        tensor(np.arange(10)[None, :] // 5 == z["side"][:, None]),
        tensor(np.concatenate([z["ten_y"], z["go"]], 2).astype("f")),
        tensor(z["win"].astype("f")),
        tensor(targets(z)),
    )
    for s, choices in [(s, MAIN) for s in SPLITS] + [("strict", TEST)]:
        te = z["test_" + s] & m
        valid = te.any(1)
        for key in choices:
            start = time.monotonic()
            ages = dict(single=[32], initial=[0], early=[16], recent=[16, 32]).get(key, [0, 16, 32])
            tr = z["train_" + s] & np.isin(z["age"], ages)
            split = tr[valid], te[valid]
            x = tensor(features(z, key))
            rel = pair(z, key)
            p = torch.stack([fit(x, rel, *args, split, key, seed) for seed in SEEDS]).cpu().numpy()
            assert np.isfinite(p).all() and p.shape == (len(SEEDS), m.sum(), 652)
            np.testing.assert_allclose(p[:, :, :11].sum(2), 1.0, atol=2.0e-6)
            assert not p[:, :, :10][:, ~z["ten_live"][m]].any()
            np.savez(path(s, key), r=z["r"][m], tick=z["tick"][m], v=z["v"][m], pred=p)
            print(s, key, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    run()
