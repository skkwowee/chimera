"""Kyanite. Can C4 and route context refine first and later hazards?

Spectator only. Same Linked architecture as Jasper. Compare carrying
information vs masked and rotated inventory, full movement vs current
position control. At test integrate linked count probabilities with
Jasper count prices without any future values.
"""

import time

import numpy as np
import torch
from jaspernet16 import SEEDS, SPLITS, fit, targets, tensor
from kyaniteplant16 import OUT, features, load

MAIN = ("link", "missing", "rotate", "static")
TEST = ("physical", "silent", "wrong", "no_route")


def path(s, k):
    return OUT / f"kyanitelink-{s}-{k}-local.npz"


def run():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = load()
    args = (
        tensor(z["ten_live"]),
        tensor(np.arange(10)[None, :] // 5 == z["side"][:, None]),
        tensor(z["ten_y"].astype("f")),
        tensor(z["win"].astype("f")),
    )
    for s, choices in [(s, MAIN) for s in SPLITS] + [("strict", TEST)]:
        split = z["train_" + s], z["test_" + s]
        for key in choices:
            start = time.monotonic()
            x, g = features(z, key)
            inputs = tensor(x), tensor(g)
            p = torch.stack([fit(*inputs, *args, tensor(targets(z)), split, key, seed) for seed in SEEDS]).cpu().numpy()
            assert np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1
            np.testing.assert_allclose(p[:, :, :11].sum(2), 1.0, atol=2.0e-6)
            assert not p[:, :, :10][:, ~z["ten_live"]].any()
            np.savez(path(s, key), r=z["r"], tick=z["tick"], v=z["v"], pred=p)
            print(s, key, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    run()
