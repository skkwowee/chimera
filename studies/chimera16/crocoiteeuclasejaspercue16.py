"""Refit shot vs step history with living teammate rotations, stale windows
and a count of occupied time windows per actor."""

import numpy as np
from crocoiteeuclasejaspernet16 import (
    DATA,
    OUT,
    RAY,
    SEEDS,
    SPLITS,
    compile_process,
    design,
    extra,
    fit,
    predict,
    torch,
)

FILE = OUT / "crocoiteeuclasejaspercue-local.npz"
MODES = ("shot", "step", "live", "count", "stale", "actor", "rival")


def rotate(alive):
    n = len(alive)
    i = np.arange(10)
    perm = np.broadcast_to(i, alive.shape).copy()
    for shift in range(4, 0, -1):
        j = i // 5 * 5 + (i + shift) % 5
        perm = np.where(alive & alive[:, j], j, perm)
    np.testing.assert_array_equal(np.take_along_axis(alive, perm, 1), alive)
    np.testing.assert_array_equal(np.sort(perm, axis=1), np.broadcast_to(i, (n, 10)))
    return perm


def options(b):
    f = extra(b)
    x = f["fire"]
    perm = rotate(b["alive"])
    i = np.arange(10)[:, None]
    j = (1 - i // 5) * 5 + np.arange(5)
    live = x[np.arange(len(x))[:, None, None], perm[:, i], perm[:, j] % 5]
    shot = x.copy()
    shot[..., [9, 10, 11, 15, 16, 17]] = 0
    stale = f["old"].copy()
    stale[..., :6] = 0
    count = x.astype("f")
    count[..., 6:] = (
        x[..., 6:].reshape(*x.shape[:-1], 4, 3).mean(-1, keepdims=True).repeat(3, -1).reshape(*x.shape[:-1], 12)
    )
    return dict(
        shot=shot,
        step=x & ~shot,
        live=live,
        stale=stale,
        count=count,
        actor=x * (np.arange(18) >= 12),
        rival=x * (np.arange(18) < 12),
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
            out[split + "_" + mode] = predict(call, v, b["alive"], b["killer"])
            print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
