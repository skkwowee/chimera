"""Do joint responses to a third player improve held-out forecasts?"""

import numpy as np
from crocoiteeuclasetopazrace16 import OUT, SEEDS, SPLITS, inputs, torch
from crocoiteeuclasezirconcue16 import FILE as CUE
from crocoiteeuclasezirconnet16 import compile_process, fit, integrate

FILE = OUT / "crocoiteeuclasezirconfocus-local.npz"
MODES = ("blank", "cover", "same", "different", "move", "old", "wrong", "free", "step", "shot")


def main():
    torch.use_deterministic_algorithms(True)
    b = inputs()
    out = {}
    x = b.pop("x")
    call = compile_process(rosters=True)
    with np.load(CUE) as c:
        for mode in MODES:
            b["x"] = np.concatenate([x, c[mode]], -1)
            for split in SPLITS:
                draws = [fit(b, split, "duel", seed) for seed in SEEDS]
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
