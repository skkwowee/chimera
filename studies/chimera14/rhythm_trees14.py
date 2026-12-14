"""Pool activity transitions and posture among all active and less mobile players."""

import numpy as np
import torch
from features14 import OUT, development, tensors
from rhythm14 import changes
from search14 import RHYTHM_TREES, run


def blocks(d, h):
    _, x, v, live = tensors(d, h, "cpu")
    last = torch.cat([changes(batch)[:, -1].clone() for batch in torch.cat([x, v], -1).split(256)])
    last = last.reshape(len(d), 2, 5, -1)
    active = live.reshape(len(d), 2, 5, 1)
    moved = torch.as_tensor(np.linalg.norm(h[:, -1, :, :3] - h[:, 0, :, :3], axis=2))
    quiet = active & (moved.reshape(len(d), 2, 5, 1) <= 200)
    stats = {}
    for name, mask in [("rhythm", active), ("quiet", quiet)]:
        count = mask.sum(2)
        avg = (last * mask).sum(2) / count.clamp_min(1)
        maximum = last.masked_fill(~mask, -torch.inf).amax(2)
        maximum = torch.where(count > 0, maximum, 0.0)
        stats[name] = torch.cat([count.float(), avg, maximum], -1).flatten(1).numpy()
        assert np.isfinite(stats[name]).all()
    return stats


if __name__ == "__main__":
    torch.set_num_threads(3)
    path = OUT / "rhythm_features.npz"
    if not path.exists():
        d, h, _, _ = development()
        with np.load(OUT / "sync_features.npz") as features:
            assert len(d) == len(features["state"])
            np.savez(path, **features, **blocks(d, h))
    run(tuple(RHYTHM_TREES), "rhythm_trees", path.name)
