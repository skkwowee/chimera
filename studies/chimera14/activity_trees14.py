"""Compare activity summaries and separate the objective clock from earlier movement."""

import numpy as np
import torch
from activity14 import trailing
from features14 import OUT, development, make_blocks
from group_trees14 import social_block
from history14 import prior
from joint14 import inputs
from search14 import ACTIVITY_TREES, run


def extend(blocks, d, h, r):
    _, x, live = inputs(d, h, r, "cpu")
    v = torch.cat([trailing(part)[:, -1].clone() for part in x.split(128)])
    v = v.reshape(len(d), 2, 5, -1)
    mask = live.reshape(len(d), 2, 5, 1)
    avg = (v * mask).sum(2) / mask.sum(2)
    top = v.masked_fill(~mask, -torch.inf).amax(2)
    blocks["activity"] = torch.cat([avg.flatten(1), avg[:, 0] - avg[:, 1], top.flatten(1)], 1).numpy()
    blocks["clock"] = blocks["prior"][:, [0, 1, 3]]
    blocks["pace"] = blocks["prior"][:, [2, *range(4, 16)]]
    assert all(np.isfinite(v).all() for v in blocks.values())


if __name__ == "__main__":
    torch.set_num_threads(3)
    path = OUT / "activity_features.npz"
    if not path.exists():
        d, h, r, _ = development()
        blocks = dict(**make_blocks(d, h, r), social=social_block(d, h), prior=prior(d, h))
        extend(blocks, d, h, r)
        np.savez(path, **blocks)
    run(tuple(ACTIVITY_TREES), "activity_trees", path.name)
