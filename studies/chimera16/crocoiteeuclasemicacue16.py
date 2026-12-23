"""Refit signed exchange likelihood with actor-specific shots, movement
and projected teammate access. Every comparison uses the same feature width."""

import numpy as np
from crocoiteeuclasekyaniteshot16 import options as shots
from crocoiteeuclaselapisteam16 import options as support
from crocoiteeuclasemicanet16 import OUT, RAY, SEEDS, SPLITS, compile_process, data, fit, integrate, torch

FILE = OUT / "crocoiteeuclasemicacue-local.npz"
MODES = ("pad", "shot", "step", "stale", "wrong", "team", "back", "swap", "both")


def features(b):
    with np.load(RAY) as r:
        tm = support(b, r["projection"])
    sh = shots(b)
    return {
        name: np.concatenate(
            [
                sh["shot" if name == "both" else name if name in ("shot", "step", "stale", "wrong") else "zero"],
                tm["both" if name in ("both", "team") else name if name in ("back", "swap") else "zero"],
            ],
            -1,
        )
        for name in MODES
    }


def main():
    torch.use_deterministic_algorithms(True)
    b = data()
    base = b["x"]
    export = compile_process(rosters=True)
    out = {}
    extra = features(b)
    for split in SPLITS:
        for mode in MODES:
            key = split + "_" + mode
            b["x"] = np.concatenate([base, extra[mode]], -1)
            rate = np.mean([fit(b, split, "one", seed) for seed in SEEDS], axis=0)
            out[key] = integrate(export, rate, b)
            print(key, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
