"""Test decaying memory and group responses to a replay-reported cue."""

import numpy as np
import torch
from fineplayer15 import FRESH, SEEDS, objective
from scene15 import Scene, main
from swing15 import DEST
from torch import nn

MODES = ("zero", "current", "memory", "response", "peer", "other")


class Memory(Scene):
    def __init__(self, mode):
        super().__init__(mode)
        self.embed[0] = nn.Linear(84, 64)


def make(h, signals, mode):
    active = h[..., 5] > 0
    marked = signals[..., 0] > 0
    if mode == "peer":
        grouped = active.reshape(len(h), 17, 2, 5)
        rank = grouped.cumsum(3) - 1
        order = np.argsort(~grouped, axis=3, kind="stable")
        idx = np.take_along_axis(order, (rank + 1) % grouped.sum(3, keepdims=True).clip(min=1), 3)
        original = marked.reshape(grouped.shape)
        altered = np.take_along_axis(original, np.where(grouped, idx, np.arange(5)), 3)
        np.testing.assert_array_equal(original.sum(3), altered.sum(3))
        marked = altered.reshape(marked.shape)
    t = np.arange(17)[None, :, None]
    last = np.maximum.accumulate(np.where(marked, t, -1), 1)
    age = t - last
    weight = np.exp(-age * 0.25) * (last >= 0) * active
    pos = h[..., :3] / 1000
    origin = np.take_along_axis(pos, last.clip(min=0)[..., None], 1)
    drift = np.linalg.norm(origin - pos, axis=-1)
    channels = [marked, weight, weight * drift, weight * (age > 0)]
    # For each responding player, measure displacement since another player's cue.
    out = np.zeros((*weight.shape, 4), np.float32)
    for k in range(10):
        same = np.arange(10) // 5 == k // 5
        before = np.take_along_axis(pos, last[:, :, k, None, None].clip(min=0), 1)
        distance = np.linalg.norm(pos - origin[:, :, k, None], axis=-1)
        previous = np.linalg.norm(before - origin[:, :, k, None], axis=-1)
        w = weight[:, :, k, None] * (age[:, :, k, None] > 0) * active
        for j, mask in enumerate([same & (np.arange(10) != k), ~same]):
            out[..., 2 * j] += w * mask * np.exp(-distance)
            out[..., 2 * j + 1] += w * mask * (previous - distance)
    a = np.concatenate([np.stack(channels, -1), out], 3).astype(np.float32)
    if mode == "zero":
        a.fill(0)
    if mode == "current":
        a[..., 1:] = 0
    if mode == "memory":
        a[..., 4:] = 0
    if mode == "other":
        a[..., 1:4] = 0
    if mode == "peer":
        a[..., 0] = signals[..., 0]
    assert np.isfinite(a).all()
    return a


def run(transfer=False):
    from features14 import development

    _, h, _, _ = development()
    marks = np.load(DEST / "observed_local.npy", mmap_mode="r")

    def transform(inputs, mode):
        c, x, alive = inputs
        added = np.concatenate([make(h[ix], marks[ix], mode) for ix in np.array_split(np.arange(len(h)), 80)])
        return c, torch.cat([x, torch.tensor(added, device=x.device)], -1), alive

    main(
        "cuetransfer" if transfer else "cuememory",
        ("response", "peer", "current") if transfer else MODES,
        (*SEEDS, *FRESH),
        extra=objective,
        map_transform=transform,
        exclude_maps=transfer,
        factory=Memory,
    )


if __name__ == "__main__":
    import sys

    run("--maps" in sys.argv)
