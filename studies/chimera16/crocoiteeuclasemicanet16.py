"""Recover joint counts and actor risks from matched signed-margin fits."""

import numpy as np
from crocoiteeuclaselapismask16 import BITS, SIDE, compile_process, predict
from crocoiteeuclaselapisscale16 import DATA, OUT, RAY, SEEDS, SPLITS, design, fit, torch
from crocoiteeuclaselapisscale16 import FILE as SCALE

FILE = OUT / "crocoiteeuclasemicanet-local.npz"
MODES = ("mid", "one", "two", "four", "total", "individual")
GROUP = BITS.reshape(-1, 2, 5).sum(-1).astype(int) @ np.array([6, 1])


def integrate(export, rate, b):
    dist = np.zeros((len(rate), 1024))

    def collect(*args):
        return export(*args, dist)

    p = predict(collect, rate, b["alive"], b["killer"])
    np.testing.assert_allclose(dist @ BITS, p[:, :10], atol=1e-10)
    np.testing.assert_allclose(dist @ np.eye(11)[(BITS @ SIDE).astype(int) + 5], p[:, 10:21], atol=1e-10)
    return np.c_[p, dist @ np.eye(36)[GROUP]]


def data():
    with np.load(DATA) as a, np.load(RAY) as r:
        b = dict(a)
        b["x"] = design(b, r["projection"], "project")
    return b


def main():
    torch.use_deterministic_algorithms(True)
    b = data()
    export = compile_process(rosters=True)
    out = {}
    with np.load(SCALE) as c:
        for split in SPLITS:
            for mode in MODES:
                key = split + "_" + mode
                v = np.mean([fit(b, split, mode, seed) for seed in SEEDS], axis=0)
                out[key] = integrate(export, v, b)
                np.testing.assert_array_equal(out[key][:, :39], c[key])
                out[key + "_rate"] = v
                print(key, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
