"""Refit exposure timing with matched feature width and association controls."""

import numpy as np
from crocoiteeuclasetopazcue16 import FILE as CUE
from crocoiteeuclasetopazcue16 import MODES
from crocoiteeuclasetopazrace16 import OUT, SEEDS, SPLITS, fit, inputs, torch

__all__ = ["FILE", "MODES"]
FILE = OUT / "crocoiteeuclasetopazrich-local.npz"


def main():
    torch.use_deterministic_algorithms(True)
    b = inputs()
    out = {}
    x = b.pop("x")
    with np.load(CUE) as c:
        for mode in MODES:
            b["x"] = np.concatenate([x, c[mode]], -1)
            for split in SPLITS:
                out[split + "_" + mode] = np.mean([fit(b, split, "split", seed) for seed in SEEDS], 0)
                print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
