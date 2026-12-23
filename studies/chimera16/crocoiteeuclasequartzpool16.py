"""Refit the pooled conditional support model with equal-width teammate controls."""

import numpy as np
from crocoiteeuclasequartzcue16 import FILE as CUE
from crocoiteeuclasequartzpath16 import OUT, SEEDS, SPLITS, dataset, fit, torch

MODES = ("pad", "ready", "react", "wrong")
FILE = OUT / "crocoiteeuclasequartzpool-local.npz"
__all__ = ["FILE", "MODES"]


def main():
    torch.use_deterministic_algorithms(True)
    b = dataset()
    out = {}
    x = b.pop("x")
    with np.load(CUE) as c:
        for mode in MODES:
            b["x"] = np.concatenate([x, c[mode]], -1)
            for split in SPLITS:
                out[split + "_" + mode] = np.mean([fit(b, split, "pool", seed) for seed in SEEDS], 0)
                print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
