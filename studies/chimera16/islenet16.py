"""Refit the three-seed directed engagement network at preplant pauses.

Use the original architecture, optimizer, checkpoints and message-passing
controls. Kill hazards now span ticks 1..63 and 64..320. Damage ends at
tick 192. Peer swaps weapon mechanics, wrong reassigns cue and reaction
histories among living teammates, quiet suppresses that block, back
reverses the velocity probes. Current pose and lateral probes stay fixed.
Development only. Every weight and normalization is fitted within fold.
"""

import argparse
import time

import numpy as np
import torch
from havennet16 import KEYS, POINTS, SEEDS, one, pack
from history16 import OUT
from islegrid16 import FILE, SPLITS


def read():
    with np.load(FILE) as f:
        return dict(f)


def path(split, key):
    return OUT / f"islenet-{split}-{key}-local.npz"


def train(z, key, split):
    start = time.monotonic()
    data = pack(z, key, split)
    use = data[1].any(0)
    runs = [one(data, key, s) for s in SEEDS]
    out = {"r": z["r"][use], "tick": z["tick"][use]}
    for step in POINTS:
        p, j = [np.stack([run[step][k] for run in runs]).mean(0) for k in range(2)]
        assert np.isfinite(p).all() and p.min() >= 0 and p.sum((2, 3)).max() <= 1.00001
        assert not (p * ~z["valid"][use, None, None, :]).any()
        np.testing.assert_allclose(p[:, 0], j.sum(-1), atol=1e-6)
        out["q" + str(step)] = p
        out["joint" + str(step)] = j.reshape(len(j), 2, 2, 25, 4).sum(3).reshape(len(j), 4, 4)
        if step == POINTS[-1]:
            out["detail"] = j
    np.savez(path(split, key), **out)
    print(
        split,
        key,
        round(time.monotonic() - start, 2),
        "s",
        torch.cuda.max_memory_allocated() // 2**20,
        "MiB",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--model", choices=KEYS)
    opt = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), torch.__version__, flush=True)
    z = read()
    for split in [opt.split] if opt.split else SPLITS:
        for key in [opt.model] if opt.model else KEYS:
            train(z, key, split)


if __name__ == "__main__":
    main()
