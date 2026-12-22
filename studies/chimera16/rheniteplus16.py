"""Rhenite. Transfer +32 teammate forecasts to exact +38 updates.

Always evaluate on the same Peridot wounds. Fit the coupled heads
with identical batches and time budget. Match uses only exact
windows. Broad trains only on earlier sampled windows, omitting
their unavailable quiet assignment targets. Together uses both.
No pose between +32 and +38 enters broad training observations.
"""

import time

import numpy as np
import torch
from rhenitegear16 import SEEDS, SPLITS, actors, fit, labels, tensor
from rhenitewide16 import OUT, load

MAIN = ("together", "match", "broad", "peer", "old", "blind")
TEST = ("direct", "onlystart", "early", "quiet", "body", "nostep", "nogun", "noscreen", "solo", "nohist")


def path(s, k):
    return OUT / f"rheniteplus-{s}-{k}-local.npz"


def run():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = load()
    m = z["exact"]
    change = 1 + np.sign(z["them"] - z["us"])
    args = (
        tensor(z["live"]),
        tensor(z["live"] & (np.arange(5) != z["v"][:, None] % 5)),
        tensor(z["quiet"]),
        tensor(labels(z)),
        tensor(z["win"].astype("f")),
        tensor(change),
    )
    for s, choices in [(s, MAIN) for s in SPLITS] + [("strict", TEST)]:
        te = z["test_" + s] & m
        ok = te.any(1)
        for key in choices:
            tr = z["train_" + s] & (m if key == "match" else ~m if key == "broad" else True)
            split = tr[ok], te[ok]
            start = time.monotonic()
            x = tensor(actors(z, key))
            p = torch.stack([fit(x, *args, split, key, seed) for seed in SEEDS]).mean(0).cpu().numpy()
            assert np.isfinite(p).all()
            assert p.shape == (m.sum(), 54) and p.min() >= 0 and p.max() <= 1
            np.savez(path(s, key), r=z["r"][m], tick=z["tick"][m], v=z["v"][m], pred=p)
            print(s, key, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    run()
