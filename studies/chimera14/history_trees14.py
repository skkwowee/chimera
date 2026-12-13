"""Evaluate accumulated context in development-only tree models."""

import numpy as np
import torch
from features14 import OUT, development, make_blocks
from group_trees14 import social_block
from history14 import prior
from search14 import HISTORY, run

if __name__ == "__main__":
    torch.set_num_threads(3)
    path = OUT / "history_features.npz"
    if not path.exists():
        d, h, r, _ = development()
        np.savez(path, **make_blocks(d, h, r), social=social_block(d, h), prior=prior(d, h))
    run(tuple(HISTORY), "history_trees", path.name)
