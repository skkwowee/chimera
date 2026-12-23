"""Use the zero padding of Zincite instant for target competition features."""

import os
import time

import numpy as np
from crocoiteeuclasenovaaim16 import FILE as AIM
from crocoiteeuclasenovadata16 import FILE as DATA
from crocoiteeuclasenovaready16 import FILE as READY
from crocoiteeuclasezincitefinal16 import CUE, OUT, RAY, SEEDS, SPLITS, fields, fit, inputs, torch
from crocoiteeuclasezincitefinal16 import FILE as PRIOR

PRECISION = ("sight", "held", "lagged")
EXTRA = ("steady", "burst", "swapped", "slow", "fire")


def design(b, mode):
    lateral = fields(b)["self"]
    i = np.arange(10)[:, None]
    j = 5 * (1 - i // 5) + np.arange(5)
    with (
        np.load(CUE) as f,
        np.load(RAY) as ray,
        np.load(AIM if mode in PRECISION else READY if mode in EXTRA else DATA) as data,
    ):
        extra = np.zeros((*b["mask"].shape, 9), dtype="f")
        extra[..., :3] = ray["instant"][:, j, i % 5]
        extra *= b["mask"][..., None]
        v = data[mode]
        assert not lateral[..., 4:].any()
        lateral[..., 4:] = v[..., :8]
        extra[..., 3:7] = v[..., 8:]
        return np.concatenate([b["x"], lateral, f["cover"], extra], -1)


def main():
    torch.use_deterministic_algorithms(True)
    b = inputs()
    mode = os.environ.get("NOVA", "full")
    b["x"] = design(b, mode)
    out = {}
    for split in SPLITS:
        draws = []
        for seed in SEEDS:
            v, h, _ = fit(b, split, "ordered", seed)
            draws.append(v)
            print(mode, split, seed, time.time(), torch.cuda.max_memory_allocated())
        out[split] = np.mean(draws, axis=0)
        if mode == "base":
            with np.load(PRIOR) as f:
                np.testing.assert_allclose(out[split], f[split + "_instant_rate"], atol=1e-6)
    np.savez(OUT / ("crocoiteeuclasenova" + mode + "-local.npz"), **out)


if __name__ == "__main__":
    main()
