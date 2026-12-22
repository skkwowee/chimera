"""Axinite. Decompose the role of recent aim and reciprocal exposure.

Keep the ten personal representations, graph, event labels and costs
identical. Stale uses the older line estimates at minus 16 ticks.
Snapshot uses current lines. Both keep recent directed damage.
Mirror replaces a subset of history and teammate summaries with
reciprocal information about the chosen opponent. Companion zeroes
those channels for a comparison at matched width. Only the pair
decoder inputs are perturbed. Development spectator study.
"""

import time

import numpy as np
import torch
from axinitenet16 import CACHE, SEEDS, SPLITS, features, fit, load, targets, tensor, transfer

MAIN = ("snapshot", "stale")
TEST = ("mirror", "companion", "aimless", "geometry")


def path(s, k):
    return CACHE / f"axinitetime-{s}-{k}-local.npz"


def pair(z, key):
    p = z["edge"]
    e = np.zeros_like(p)
    if key in ("snapshot", "stale"):
        to = [0, 1, 5, 6, 9, 10, 13, 14, 23, 24]
        source = to if key == "snapshot" else [2, 3, 7, 8, 11, 12, 15, 16, 23, 24]
        e[..., to] = p[..., source]
    if key in ("mirror", "companion"):
        e[:] = p
        drop = [4, 17, 18, 19, 20, 21, 22]
        e[..., drop] = 0
        if key == "mirror":
            back = p.reshape(-1, 2, 5, 5, 25)[:, ::-1].transpose(0, 1, 3, 2, 4).reshape(p.shape)
            e[..., drop] = back[..., [0, 2, 13, 14, 16, 23, 24]]
    if key == "aimless":
        keep = [1, 3, 5, 7, 9, 11, 13, 15, 17, 18, 19, 23, 24]
        e[..., keep] = p[..., keep]
    if key == "geometry":
        e[:, :, :, :5] = p[:, :, :, :5]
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
