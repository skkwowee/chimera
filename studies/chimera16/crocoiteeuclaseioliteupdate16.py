"""Compare refreshed geometry and camera gains on the same surviving roster."""

import numpy as np
from crocoiteeuclaseioliterace16 import OUT, SEEDS, SPLITS, dataset, fit, torch
from crocoiteeuclaseioliterefresh16 import FILE as FRESH
from crocoiteeuclaseioliterefresh16 import MODES

__all__ = ["FILE", "MODES"]
FILE = OUT / "crocoiteeuclaseioliteupdate-local.npz"


def main():
    torch.use_deterministic_algorithms(True)
    c = dataset()
    with np.load(FRESH) as a:
        c.update(dict(a))
    out = {}
    for mode in MODES:
        for split in SPLITS:
            out[split + "_" + mode] = np.mean([fit(c, split, mode, seed) for seed in SEEDS], 0)
            print(mode, split, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
