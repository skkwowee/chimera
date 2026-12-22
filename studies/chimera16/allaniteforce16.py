"""Allanite. How does sharing a line affect immediate survival?

Refine the one-unit no-loss penalty in a separate development sweep.
Each shooter has a budget. Normalize the two-way exposure by the
larger of one and the number of active targets seen by the shooter.
Use the stronger direction on mutual lines. Penalize both surviving
plus a smaller penalty for the target surviving. Explore a continuous
aim score, doubled training, movement and timing controls. All terms
are learned around a fixed offset in training and evaluation.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import time

import numpy as np
import torch
from allanitenet16 import (
    EARLY,
    FILE,
    OUT,
    REV,
    SEEDS,
    SETS,
    SPLIT,
    START,
    STEPS,
    Exchange,
    K,
    V,
    align,
    development,
    fit,
    indices,
    inputs,
    splits,
    summary,
    targets,
    tensor,
    truth,
)

MAIN = ("share", "plain")
TEST = ("fixed", "soft", "assign", "lag", "still", "double", "extend", "quiet", "stack")


def path(s, k):
    return OUT / f"allaniteforce-{s}-{k}-local.npz"


def signals(t, key):
    frame = 3 if key == "lag" else 5
    g = t["geom"][:, frame]
    pos = t["pos"][:, :, frame]
    live = t["live"]
    hot = (pos[:, :, 8] > 0) & (pos[:, :, 9] == 0) & live
    raw = (0.65 * g[..., 6] + 0.35 * g[..., 7]) * hot[:, :, None] * live[:, None, :]
    view = raw[:, V, K].reshape(len(live), 10, 5)
    weight = (view / 0.6).clip(0, 1) if key == "soft" else (view > 0.5).astype("f")
    if key not in ("stack", "fixed"):
        weight = weight / weight.sum(2, keepdims=True).clip(1)
    if key == "assign":
        peer = indices(live)
        weight = weight[np.arange(len(live))[:, None], peer] * live[:, :, None]
    v = weight.reshape(len(live), 50)
    a, b = v[:, :25], v[:, REV[:25]]
    edge = np.maximum(a, b)
    target = np.c_[b.reshape(-1, 5, 5).sum(2), a.reshape(-1, 5, 5).sum(1)]
    if key in ("plain", "fixed"):
        target *= 0
    if key == "double":
        edge *= 0
        target *= 0
    return np.c_[1.5 * edge, 0.45 * target].astype("f")


class Intensity(Exchange):
    def __init__(self, *args):
        super().__init__(*args)
        stay = 1 - SETS
        self.cost = tensor(np.c_[stay[:, V[:25]] * stay[:, K[:25]], stay].T.copy())

    def forward(self, x, e, z, live, op, offset):
        out = super().forward(x, e, z, live, op, offset)
        return out[0] - offset[..., 1:] @ self.cost, *out[1:]


def main():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    with np.load(FILE) as f:
        t = align(dict(f))
    with np.load(START) as f:
        u = dict(f)
    with np.load(EARLY) as f:
        h = dict(f)
    for data in (u, h):
        np.testing.assert_array_equal(data["e"], t["e"])
    d = development()[0]
    v = truth(t, u)
    onset = targets(t, h, True)[..., 0]
    y = np.c_[v["index"], t["won"]]
    pairs = np.searchsorted([48, 128], u["duel"][:, REV])
    target = tensor(y), tensor(np.stack([v["who"], onset], -1)), tensor(np.stack([pairs, v["lag"], v["both"]], -1))
    for s in SPLIT:
        split = splits(d, t, s)
        for key in MAIN + (TEST if s == "strict" else ()):
            ts = time.monotonic()
            flags = signals(t, key)
            prior = tensor(np.concatenate([u[s], np.broadcast_to(flags, (len(split[0]), *flags.shape))], 2))
            args = inputs(t, u, u["info"], "nosound" if key == "quiet" else key)
            steps = STEPS * (2 if key in ("double", "extend") else 1)
            p = (
                torch.stack([fit(args, target, prior, split, key, seed, Intensity, steps) for seed in SEEDS])
                .mean(0)
                .cpu()
                .numpy()
            )
            assert p.shape == (len(y), 1475) and np.isfinite(p).all()
            np.testing.assert_allclose(p[:, :1024].sum(1), 1, atol=3.0e-6)
            assert not p[:, 1174:1474].reshape(-1, 3, 50, 2).sum((1, 3))[~args[4].cpu().numpy()].any()
            np.savez(path(s, key), **summary(t, v, p))
            print(s, key, round(time.monotonic() - ts, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    main()
