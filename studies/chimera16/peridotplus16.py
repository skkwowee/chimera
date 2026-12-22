"""Peridot. Replicate the 128-step helper model on all partitions.

Use the same joint network and fit schedule for cue controls. Remove
recent direction independently from range and motion. Exploratory
comparison after reviewing the strict 84 vs 128 step sensitivity.
"""

import time

import numpy as np
import torch
from peridotgear16 import OUT, SEEDS, SPLITS, actors, fit, labels, load, tensor

MAIN = ("long", "peer", "old", "nogun", "nostep", "blind")
TEST = ("early", "frozen", "body", "noscreen", "quiet", "onlystart")


def path(s, k):
    return OUT / f"peridotplus-{s}-{k}-local.npz"


def run():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = load()
    change = 1 + np.sign(z["them"] - z["us"])
    args = (tensor(z["live"]), tensor(labels(z)), tensor(z["win"].astype("f")), tensor(change))
    for s, choices in [(s, MAIN) for s in SPLITS] + [("strict", TEST)]:
        split = z["train_" + s], z["test_" + s]
        for key in choices:
            start = time.monotonic()
            x = tensor(actors(z, key))
            p = torch.stack([fit(x, *args, split, "broad", seed) for seed in SEEDS]).mean(0).cpu().numpy()
            assert np.isfinite(p).all()
            np.testing.assert_allclose(p[:, :240].reshape(-1, 5, 48).sum(2), 1.0, atol=2.0e-6)
            np.savez(path(s, key), r=z["r"], tick=z["tick"], v=z["v"], pred=p)
            print(s, key, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    run()
