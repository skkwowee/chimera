"""First incoming positive gun damage on a link after a quarter-second buffer.
Retain all eligible links at prediction time, including competing deaths."""

import numpy as np
from crocoiteeuclasetopazrace16 import OUT, SEEDS, SPLITS, fit, inputs, targets, torch

FILE = OUT / "crocoiteeuclasezirconlead-local.npz"
MODES = ("binary", "split", "factor", "both")


def target(b):
    inc = b["eligible"] & (b["give"] < b["take"]) & (b["give"] <= 64)
    early = inc & (b["give"] < 16)
    late = inc & ~early
    return early, late


def main():
    torch.use_deterministic_algorithms(True)
    b = inputs()
    early, late = target(b)
    b["actual"] = np.stack([early, late], -1)
    b["delayed"] = late
    for mode in MODES:
        np.testing.assert_array_equal(targets(b, mode)[..., int(mode != "binary")], late)
    print("early and late", early.sum(), late.sum(), flush=True)
    out = {}
    for split in SPLITS:
        for mode in MODES:
            out[split + "_" + mode] = np.mean([fit(b, split, mode, seed) for seed in SEEDS], 0)
            print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
