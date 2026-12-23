"""Replace mixed-camera controls after excluding the defender from cover."""

import numpy as np
from crocoiteeuclasespinelfix16 import FILE as ANGLE
from crocoiteeuclasespinelfix16 import data
from crocoiteeuclasespinelnet16 import CUE, OUT, SEEDS, SPLITS, compile_process, fit, integrate, torch
from crocoiteeuclasespinelnet16 import FILE as NET

FILE = OUT / "crocoiteeuclasespinelrepair-local.npz"
MODES = ("open", "delayed", "sustain", "lethal", "still", "attack", "away", "cover", "wrong")


def main():
    torch.use_deterministic_algorithms(True)
    b = data()
    with np.load(CUE) as c, np.load(ANGLE) as a, np.load(NET) as old:
        b["x"] = np.concatenate([b["x"], c["peak"]], -1)
        b.update(dict(a))
        out = {k: old[k] for k in old if "_away" not in k}
    call = compile_process(rosters=True)
    for split in SPLITS:
        for mode in ("away", "cover"):
            draws = [fit(b, split, mode, seed) for seed in SEEDS]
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
