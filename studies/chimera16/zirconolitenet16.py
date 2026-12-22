"""Zirconolite. Shared bearing estimates as spectator features.

Train all three ages and evaluate the +32 death and action clocks.
Add a personal estimate of distance, aim, wall access and projected
cover under team hypotheses about the other participant in the duel.
This uses both teams' telemetry. The no-report prior retains the
friendly geometry. Empty adds zeros. Other controls hold the actor
poses and histories fixed but change how the reports are combined.
"""

import time

import numpy as np
import torch
from tourmalinitenet16 import SEEDS, SPLITS, fit, indices, targets, tensor, transfer
from tourmalinitenet16 import features as original
from zirconoliteten16 import CACHE, load

MAIN = ("pooled", "own", "prior", "empty")
TEST = (
    "team",
    "rotate",
    "misassign",
    "update",
    "step",
    "later",
    "fixed",
    "reverse",
    "silent",
    "misplaced",
    "motion",
    "solo",
)


def path(s, k):
    return CACHE / f"zirconolitenet-{s}-{k}-local.npz"


def features(z, key):
    x = original(z, key)
    u = z.get("beam_" + key, z["beam_pooled"]).copy()
    if key == "empty":
        u[:] = 0
    if key == "fixed":
        u[:, :, 13:16] = 0
    if key == "reverse":
        u[:, :, 13:16] = u[:, :, 16:19]
    if key == "misassign":
        u = u[np.arange(len(x))[:, None], indices(z["ten_live"])]
    return np.concatenate([x, u[:, :, :16], u[:, :, 19:]], 2)


def run():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = transfer(load())
    m = z["age"] == 32
    args = (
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
            p = torch.stack([fit(x, *args, split, key, seed) for seed in SEEDS]).cpu().numpy()
            assert np.isfinite(p).all() and p.shape == (len(SEEDS), m.sum(), 352)
            np.testing.assert_allclose(p[:, :, :11].sum(2), 1.0, atol=2.0e-6)
            assert not p[:, :, :10][:, ~z["ten_live"][m]].any()
            np.savez(path(s, key), r=z["r"][m], tick=z["tick"][m], v=z["v"][m], pred=p)
            print(s, key, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    run()
