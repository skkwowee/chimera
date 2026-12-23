"""A return time CDF for variable deadlines, predicted at the kill."""

import numpy as np
from crocoitefeednet16 import ROOT, build, development, fit, g, sample, torch

FILE = ROOT / "crocoitefeedclock-curve-local.npz"
GRID = np.array([4, 8, 12, 16, 24, 32, 48, 64, 80, 96])


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, make = build(z, 0)
    q = a["q"]
    y = (a["lag"][:, None] <= GRID).astype("f")
    np.testing.assert_array_equal(y[:, -1], a["y"][:, 0])
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("full", "static", "stale"):
            v = fit(make(mode), y, tr[:, q], te[:, q], 629, True).sum(0)
            a[split + "_" + mode] = np.maximum.accumulate(v, axis=1)
        print(split, flush=True)
    np.savez(FILE, **a)


if __name__ == "__main__":
    main()
