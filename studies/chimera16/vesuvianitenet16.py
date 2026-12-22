"""Vesuvianite. Predict traders from joint exposure on every live player.

Refit on the 3699 injury pauses at +32. Project each actor to nine
positions and project the opposing group separately. Feed summaries
and edge changes to the first-killer, counter and survival model.
All controls preserve static observations. Fresh uses quarter-second
movement. Walk uses half a second, flat removes directional tilt and
rotate switches projected lines to the next live teammates. Keep
the full law until forming triples. Only then average predictions
over seeds for the compact archive. Development spectator data.
"""

import time

import numpy as np
import torch
from axinitepair16 import load
from scapolitenet16 import cause, fit, response
from scapolitewalk16 import CACHE, SEEDS, SPLITS, bank, inputs, targets, tensor

MAIN = ("fresh", "here", "walk", "rotate")
TEST = ("flat", "reverse", "silent", "motion", "nopair", "solo")


def path(s, k):
    return CACHE / f"vesuvianitenet-{s}-{k}-local.npz"


def read(z, file):
    with np.load(file) as f:
        for col in ("r", "tick", "v"):
            np.testing.assert_array_equal(z[col], f[col])
        return np.concatenate([f["core"], np.broadcast_to(f["triple"], (len(SEEDS), len(z["r"]), 250))], 2).astype(
            float
        )


def run():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = bank()
    a = load()
    z["frag"] = a["frag"][a["age"] == 32]
    del a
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
        tensor(cause(z)),
        tensor(response(z)),
    )
    for s, choices in [(s, MAIN) for s in SPLITS] + [("strict", TEST)]:
        te = z["test_" + s] & m
        valid = te.any(1)
        for key in choices:
            start = time.monotonic()
            ages = dict(single=[32], initial=[0], early=[16], recent=[16, 32]).get(key, [0, 16, 32])
            tr = z["train_" + s] & np.isin(z["age"], ages)
            split = tr[valid], te[valid]
            x, rel = inputs(z, key) if key in MAIN + ("flat", "reverse") else inputs(dict(z, walk=z["fresh"]), key)
            p = torch.stack([fit(x, rel, *args, split, key, seed) for seed in SEEDS]).cpu().numpy()
            assert np.isfinite(p).all() and p.shape == (len(SEEDS), m.sum(), 672)
            np.testing.assert_allclose(p[:, :, :11].sum(2), 1.0, atol=2.0e-6)
            assert not p[:, :, :10][:, ~z["ten_live"][m]].any()
            np.savez(
                path(s, key),
                r=z["r"][m],
                tick=z["tick"][m],
                v=z["v"][m],
                core=p[:, :, :422],
                triple=p[:, :, 422:].mean(0),
            )
            print(s, key, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    run()
