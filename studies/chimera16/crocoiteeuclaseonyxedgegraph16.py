"""Shared survival and ordered kills with capped pressure and unique coverage."""

import numpy as np
from crocoiteeuclaseberylgatejoint16 import OUT, SEEDS, SPLITS, compile_process, fields, inputs, integrate, torch
from crocoiteeuclaseonyxedgecue16 import FILE as CUE
from crocoiteeuclaseonyxedgenet16 import fit

FILE = OUT / "crocoiteeuclaseonyxedgegraph-local.npz"
MODES = ("pad", "direct", "edge", "wrong", "react", "move", "old")


def main():
    torch.use_deterministic_algorithms(True)
    b = inputs()
    x = np.concatenate([b["x"], fields(b)["self"]], -1)
    call = compile_process(rosters=True)
    out = {}
    with np.load(CUE) as f:
        for mode in MODES:
            b["x"] = np.concatenate([x, f[mode]], -1)
            for split in SPLITS:
                draws = [fit(b, split, "ordered", seed) for seed in SEEDS]
                v, h, p = [np.mean(xs, axis=0) for xs in zip(*draws, strict=True)]
                key = split + "_" + mode
                out[key] = integrate(call, v, b)
                out[key + "_aux"] = p
                out[key + "_rate"] = v
                out[key + "_seq"] = h
                print(mode, split, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
