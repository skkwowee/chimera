"""Zirconolite. Train five-player responses to inferred gun sectors.

Evaluate all broad +32 and exact +38 development pauses separately.
Compare anonymous reports assigned to one or all listeners with
the same action, screen and pose history. The reference zeroes
extra channels at identical width. Reverse extrapolates backwards.
Wrong transfers inferred access among live friends while keeping
their original sectors. Hidden origin never enters the network.
"""

import time

import numpy as np
import torch
from selenitegear16 import SEEDS, SPLITS, fit, labels, material, offset, tensor
from selenitegear16 import actors as root
from zirconolitebank16 import CACHE, load

MAIN = ("pooled", "own", "vanilla", "update", "team", "winner")
TEST = (
    "prior",
    "rotate",
    "wrong",
    "step",
    "others",
    "later",
    "lag",
    "reverse",
    "fixed",
    "noscreen",
    "nogun",
    "quiet",
    "solo",
    "body",
    "nostep",
    "unmasked",
)


def path(s, k):
    return CACHE / f"zirconolitegear-{s}-{k}-local.npz"


def actors(z, key):
    src = dict(lag="early").get(key, key)
    v = root(z, key)
    u = z.get("beam_" + src, z["beam_pooled"]).copy()
    if key == "vanilla":
        u[:] = 0
    if key == "fixed":
        u[:, :, 13:16] = 0
    if key == "reverse":
        u[:, :, 13:16] = u[:, :, 16:19]
    if key == "wrong":
        d = (np.arange(5)[None, :] - np.arange(5)[:, None] - 1) % 5
        peer = np.where(z["live"][:, None], d, 10).argmin(2)
        u = u[np.arange(len(v))[:, None], peer]
    return np.concatenate([v, u[:, :, :16], u[:, :, 19:]], 2)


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
