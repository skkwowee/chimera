"""Test proximity-weighted group dynamics and equal-round training in boosted trees."""

import numpy as np
import torch
from features14 import OUT, development, make_blocks, tensors
from search14 import run
from social14 import interactions


def social_block(d, h):
    # Pool over players alive now, so all were present throughout the input.
    _, x, v, live = tensors(d, h, "cpu")
    g = torch.cat([interactions(chunk) for chunk in torch.cat([x, v], -1).split(128)])
    summary = torch.cat([g[:, -1], g[:, -5:].mean(1), g[:, -1] - g[:, 0]], -1)
    summary = summary.reshape(len(d), 2, 5, -1)
    mask = live.reshape(len(d), 2, 5, 1)
    avg = (summary * mask).sum(2) / mask.sum(2)
    peak = summary.masked_fill(~mask, -torch.inf).amax(2)
    result = torch.cat([avg.flatten(1), avg[:, 0] - avg[:, 1], peak.flatten(1)], 1)
    assert torch.isfinite(result).all()
    return result.numpy()


if __name__ == "__main__":
    torch.set_num_threads(3)
    d, h, r, _ = development()
    path = OUT / "group_features.npz"
    if not path.exists():
        np.savez(path, **make_blocks(d, h, r), social=social_block(d, h))
    run(("allW", "compact", "group", "compactW", "groupW"), "group_trees", path.name)
