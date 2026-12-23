"""One shared latent layer, different output heads for order and hazard."""

import numpy as np
from crocoiteeuclaseopalnet16 import SEEDS, SPLITS, compile_process, fit, integrate, torch
from crocoiteeuclasepearlfriend16 import FILE as CUE
from crocoiteeuclasepearlfriend16 import MODES, OUT, data

FILE = OUT / "crocoiteeuclasepearlsupport-local.npz"


def main():
    torch.use_deterministic_algorithms(True)
    b = data()
    base = b["x"]
    call = compile_process(rosters=True)
    out = {}
    with np.load(CUE) as f:
        cues = dict(f)
    with np.load(OUT / "crocoiteeuclasepearlhear-local.npz") as prior:
        out.update({k: prior[k] for k in prior if k.split("_")[1] in ["ally", "pad"]})
    for split in SPLITS:
        for mode in MODES[2:]:
            b["x"] = np.concatenate([base, cues[mode]], -1)
            draws = [fit(b, split, "split", seed) for seed in SEEDS]
            v, h = [np.mean(xs, axis=0) for xs in zip(*draws, strict=True)]
            key = split + "_" + mode
            out[key] = integrate(call, v, b)
            out[key + "_rate"] = v
            out[key + "_seq"] = h
            print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
