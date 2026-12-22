"""Scapolite. Transfer projection features from the half-second pauses.

Train with all three injury ages. Only the latest has map probes.
Replace the last age's inputs with the corresponding projected
representation. Earlier ages have zero probe summaries, the same
default in all arms. Remove the four overwritten pair columns
there too. The age one-hot indicates probe availability. At test use
only +32. This is a joint development refit, spectator data only.
"""

import time

import numpy as np
import torch
from scapolitewalk16 import (
    CACHE,
    SEEDS,
    SPLITS,
    bank,
    features,
    fit,
    load,
    pair,
    targets,
    tensor,
    transfer,
)
from scapolitewalk16 import inputs as late

MAIN = ("walk", "here")
TEST = ("flat", "fresh", "rotate", "silent")


def path(s, k):
    return CACHE / f"scapolitemix-{s}-{k}-local.npz"


def inputs(z, b, k):
    m = z["age"] == 32
    x = features(z, k)
    e = pair(z, "mirror")
    e[:, :, :, [7, 8, 11, 12]] = 0
    u, v = late(b, k)
    f = torch.nn.functional.pad(tensor(x), (0, u.shape[-1] - x.shape[-1]))
    f[tensor(m)] = u
    e[tensor(m)] = v
    return f, e


def run():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = transfer(load())
    b = bank()
    for k in ("r", "tick", "v"):
        np.testing.assert_array_equal(z[k][z["age"] == 32], b[k])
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
            x, rel = inputs(z, b, key)
            p = torch.stack([fit(x, rel, *args, split, key, seed) for seed in SEEDS]).cpu().numpy()
            assert np.isfinite(p).all() and p.shape == (len(SEEDS), m.sum(), 652)
            np.testing.assert_allclose(p[:, :, :11].sum(2), 1.0, atol=2.0e-6)
            assert not p[:, :, :10][:, ~z["ten_live"][m]].any()
            np.savez(path(s, key), r=z["r"][m], tick=z["tick"][m], v=z["v"][m], pred=p)
            print(s, key, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    run()
