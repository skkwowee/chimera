"""Which death dependencies help? Matched seeds and exposure matrices."""

import numpy as np
from crocoiteeuclasegarnetfield16 import DATA, ROOT, SEEDS, SIDE, SPLITS, I, J, edges, fit, torch

FILE = ROOT / "crocoiteeuclasegarnetparts-local.npz"
MODES = ("ally", "enemy", "count", "visible")


def main():
    torch.use_deterministic_algorithms(True)
    with np.load(DATA) as a:
        b = dict(a)
    real = edges(b, False)
    same = SIDE[I] == SIDE[J]
    count = real.copy()
    count[:, :, 2:] = 0
    visible = real.copy()
    visible[:, :, [2, 4, 6, 8]] = 0
    bank = dict(ally=real * same[None, :, None], enemy=real * ~same[None, :, None], count=count, visible=visible)
    out = {}
    for split in SPLITS:
        for mode in MODES:
            out[split + "_" + mode] = np.mean([fit(b, split, seed, bank[mode]) for seed in SEEDS], axis=0)
            print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
