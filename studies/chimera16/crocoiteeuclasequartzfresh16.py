"""One shared latent layer, different output heads for order and hazard."""

import numpy as np
from crocoiteeuclaseopalnet16 import SPLITS, compile_process, fit, integrate, torch
from crocoiteeuclasequartzpeak16 import FILE as CUE
from crocoiteeuclasequartzpeak16 import OUT, data

FILE = OUT / "crocoiteeuclasequartzfresh-local.npz"
MODES = ("peak", "ally", "blank", "sham", "old")


def main():
    torch.use_deterministic_algorithms(True)
    b = data()
    base = b["x"]
    call = compile_process(rosters=True)
    out = {}
    with np.load(CUE) as f:
        cues = dict(f)
    for split in SPLITS:
        for mode in MODES:
            b["x"] = np.concatenate([base, cues[mode]], -1)
            draws = [fit(b, split, "split", seed) for seed in (14071, 16273)]
            v, h = [np.mean(xs, axis=0) for xs in zip(*draws, strict=True)]
            key = split + "_" + mode
            out[key] = integrate(call, v, b)
            out[key + "_rate"] = v
            out[key + "_seq"] = h
            print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
