"""Do we need both paths? Freeze each member of a live pair in turn."""

import numpy as np
from crocoiteeuclasehelixnet16 import DATA, SEEDS, SPLITS, fit, torch
from crocoiteeuclaseindigonet16 import OUT, RAY, design
from crocoiteeuclaseindigoray16 import FILE as SINGLE

FILE = OUT / "crocoiteeuclaseindigopeek-local.npz"
MODES = ("shooter", "victim", "pad", "triple", "average", "swapped", "chance")


def inputs(x, one, mode):
    original = x[:, :, :, -12:]
    shooter, victim = [one[:, :, :, i].reshape(original.shape) for i in range(2)]
    if mode in ("shooter", "victim", "average", "chance"):
        feat = dict(
            shooter=shooter, victim=victim, average=(shooter + victim) / 2, chance=(original + shooter + victim) / 3
        )[mode]
        return np.concatenate([x[:, :, :, :40], feat], 3)
    if mode == "pad":
        shooter = shooter * 0
        victim = victim * 0
    if mode == "swapped":
        # Exchange the two arrival hypotheses for half the pairs, consistently in reverse.
        rng = np.random.default_rng(123)
        draws = rng.integers(0, 2, size=(len(x), 5, 5, 1)).astype(bool)
        change = np.concatenate([draws, draws.transpose(0, 2, 1, 3)], 1)
        shooter, victim = np.where(change, victim, shooter), np.where(change, shooter, victim)
    return np.concatenate([x, shooter, victim], 3)


def main():
    torch.use_deterministic_algorithms(True)
    with np.load(DATA) as a, np.load(RAY) as r, np.load(SINGLE) as s:
        b = dict(a)
        np.testing.assert_array_equal(b["s"], s["s"])
        x = design(b, r["projection"], "project")
        one = s["projection"]
    out = {}
    for split in SPLITS:
        for mode in MODES:
            v = inputs(x, one, mode)
            out[split + "_" + mode] = np.mean([fit(dict(b, x=v), split, "clock", seed) for seed in SEEDS], axis=0)
            print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
