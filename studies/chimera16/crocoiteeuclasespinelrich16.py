"""Fit delayed exposure with competing attention controls."""

import numpy as np
from crocoiteeuclasespinelfix16 import FILE as ANGLE
from crocoiteeuclasespinelfix16 import data
from crocoiteeuclasespinelnet16 import CUE, OUT, SEEDS, SPLITS, compile_process, fit, integrate, torch

FILE = OUT / "crocoiteeuclasespinelrich-local.npz"
from crocoiteeuclasespinelcue16 import FILE as EXTRA
from crocoiteeuclasespinelcue16 import MODES


def main():
    torch.use_deterministic_algorithms(True)
    b = data()
    with np.load(CUE) as c, np.load(ANGLE) as a, np.load(EXTRA) as extra:
        base = np.concatenate([b["x"], c["peak"]], -1)
        b.update(dict(a))
        out = {}
        cue = dict(extra)
    call = compile_process(rosters=True)
    for split in SPLITS:
        for mode in MODES:
            b["x"] = np.concatenate([base, cue[mode]], -1)
            draws = [fit(b, split, "delayed", seed) for seed in SEEDS]
            v, h, p = [np.mean(xs, axis=0) for xs in zip(*draws, strict=True)]
            key = split + "_" + mode
            out[key] = integrate(call, v, b)
            out[key + "_aux"] = p
            out[key + "_rate"] = v
            out[key + "_seq"] = h
            print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
