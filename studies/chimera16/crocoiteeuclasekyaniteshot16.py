"""Shot and step histories for decomposing the first death likelihood.
Replace either endpoint with its living teammate while keeping the other fixed."""

import numpy as np
from crocoiteeuclasejaspercue16 import options as histories
from crocoiteeuclasejaspernet16 import DATA, OUT, RAY, SEEDS, SPLITS, compile_process, design, fit, predict, torch

FILE = OUT / "crocoiteeuclasekyaniteshot-local.npz"
MODES = ("zero", "shot", "target", "gun", "wrong", "stale", "step", "count")


def options(b):
    f = histories(b)
    ids = [6, 7, 8, 12, 13, 14]
    x = f["shot"][..., ids]
    return dict(
        zero=np.zeros_like(x),
        shot=x,
        target=x * (np.arange(6) >= 3),
        gun=x * (np.arange(6) < 3),
        wrong=f["live"][..., ids],
        stale=f["stale"][..., ids],
        step=f["step"][..., [9, 10, 11, 15, 16, 17]],
        count=f["count"][..., ids],
    )


def main():
    torch.use_deterministic_algorithms(True)
    call = compile_process()
    with np.load(DATA) as a, np.load(RAY) as r:
        b = dict(a)
        b["x"] = design(b, r["projection"], "project")
    base = b["x"]
    features = options(b)
    out = {}
    for split in SPLITS:
        for mode in MODES:
            b["x"] = np.concatenate([base, features[mode]], -1)
            v = np.mean([fit(b, split, mode, seed) for seed in SEEDS], axis=0)
            out[split + "_" + mode + "_rate"] = v
            out[split + "_" + mode] = predict(call, v, b["alive"], b["killer"])
            print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
