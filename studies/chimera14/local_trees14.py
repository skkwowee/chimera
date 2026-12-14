"""Separate explicit map information from player-relative offsets and changes."""

import numpy as np
import torch
from features14 import OUT, development
from joint14 import inputs
from relative14 import localize
from search14 import LOCAL_TREES, run


def pooled(z, alive):
    # Current turn, posture, velocity and relative centroid offsets.
    v = z[..., [3, 4, 5, 10, 11, 12, 15, 16, 17, 22, 23, 24, 28, 29, 30]]
    summary = torch.cat([v[:, -1], v[:, -5:].mean(1), v[:, -1] - v[:, -5]], -1)
    summary = summary.reshape(len(z), 2, 5, -1)
    mask = alive.reshape(len(z), 2, 5, 1)
    mean = (summary * mask).sum(2) / mask.sum(2)
    peak = summary.abs().masked_fill(~mask, 0).amax(2)
    return torch.cat([mean.flatten(1), mean[:, 0] - mean[:, 1], peak.flatten(1)], 1)


def extend_local(blocks, d, h, r):
    c, x, alive = inputs(d, h, r, "cpu")
    _, z = localize(c, x)
    blocks["relative"] = pooled(z, alive).numpy()
    blocks["neutral"] = blocks["state"][:, :20]
    # The pose block starts with seven summaries for each Cartesian coordinate.
    assert blocks["pose"].shape == (len(d), 49)
    blocks["posture"] = blocks["pose"][:, 21:]
    assert np.isfinite(blocks["relative"]).all()


if __name__ == "__main__":
    torch.set_num_threads(3)
    path = OUT / "local_features.npz"
    if not path.exists():
        d, h, r, _ = development()
        with np.load(OUT / "activity_features.npz") as features:
            blocks = dict(features)
        extend_local(blocks, d, h, r)
        np.savez(path, **blocks)
    run(tuple(LOCAL_TREES), "local_trees", path.name)
