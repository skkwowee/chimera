"""Is the extra damage class useful because of direction or just class splitting?
Only modify training labels. Always retain the true early/delayed exposure."""

import numpy as np
from crocoiteeuclasetopazrace16 import OUT, SEEDS, SPLITS, fit, inputs, torch

FILE = OUT / "crocoiteeuclasetopazduel-local.npz"
MODES = ("random", "time", "short", "long")


def main():
    torch.use_deterministic_algorithms(True)
    b = inputs()
    out = {}
    give = b["give"]
    take = b["take"]
    lag = np.minimum(give, take)
    mask = b["eligible"] & ~b["actual"].any(-1)
    assert lag[mask].min() > 0
    direction = give <= take
    shuffle = np.random.default_rng(862).random(direction.shape) < 0.5
    for mode in MODES:
        end = {"short": 16, "long": 64}.get(mode, 32)
        group = {"random": shuffle, "time": lag <= 16}.get(mode, direction)
        label = mask & (lag <= end)
        b["give"] = np.where(label & group, 1, 129)
        b["take"] = np.where(label & ~group, 1, 129)
        for split in SPLITS:
            out[split + "_" + mode] = np.mean([fit(b, split, "duel", seed) for seed in SEEDS], 0)
            print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
