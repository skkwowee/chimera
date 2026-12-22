"""Zirconolite. Separate report sharing and assignment heads.

Joint uses the identical competitive head as Own, Vanilla and Team.
Pooled in zirconolitegear16 invokes the older separate event-rate
and allocation head. Compare it separately to Joint. Stack keeps
the individual estimate and adds a second block with the change
under all reports. No opposing location is supplied.
"""

import time

import numpy as np
import torch
from selenitegear16 import SEEDS, SPLITS, fit, labels, material, offset, tensor
from zirconolitebank16 import CACHE, load
from zirconolitegear16 import actors as report

MAIN = ("joint", "stack")
TEST = ()


def path(s, k):
    return CACHE / f"zirconolitejoint-{s}-{k}-local.npz"


def actors(z, key):
    x = report(z, "joint")
    if key == "joint":
        return x
    own = report(z, "own")
    return np.concatenate([own, x[:, :, -18:] - own[:, :, -18:]], 2)


def run():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = load()
    change = 1 + np.sign(z["them"] - z["us"])
    args = (
        tensor(z["live"]),
        tensor(z["live"] & (np.arange(5) != z["v"][:, None] % 5)),
        tensor(z["quiet"]),
        tensor(labels(z)),
        tensor(z["win"].astype("f")),
        tensor(change),
    )
    for s in SPLITS:
        split = z["train_" + s], z["test_" + s]
        b = offset(z, s, material(z))
        base = tensor(b)
        prior = b[split[1]][np.argsort(np.where(split[1])[1])]
        for key in MAIN + (TEST if s == "strict" else ()):
            start = time.monotonic()
            x = tensor(actors(z, key))
            p = torch.stack([fit(x, *args, base, split, key, seed) for seed in SEEDS]).mean(0).cpu().numpy()
            assert np.isfinite(p).all() and p.shape == (len(z["r"]), 54) and p.min() >= 0 and p.max() <= 1
            np.savez(path(s, key), r=z["r"], tick=z["tick"], v=z["v"], exact=z["exact"], base=prior, pred=p)
            print(s, key, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    run()
