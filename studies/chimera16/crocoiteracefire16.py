"""Apply competing event trees to contact with the least pressured defender.
Rotate pressure, hold it fixed or remove it. Compare direct T forecasts."""

import numpy as np
from crocoitepathclear16 import designs
from crocoiteracenet16 import ROOT, development, fit, g, labels, sample, setup, tensor, torch

FILE = ROOT / "crocoiteracefire-pressure-local.npz"


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    b, _, _, lag = setup(z)
    xx = designs(d, z)
    y = tensor(labels(d, z, b, lag))
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), b["r"]):
        for mode in ("full", "both", "direct", "flat", "wrong", "distance", "mean", "stale", "still"):
            x = xx.get(mode, xx["full"]).astype("f")
            p = np.mean([fit(x, y, tr, te, s, mode) for s in (421, 422, 423)], 0)
            b[split + "_" + mode] = p[:, -1:] if mode == "direct" else p if mode == "both" else p[:, :14]
            print(split, mode, flush=True)
    np.savez(FILE, **b)


if __name__ == "__main__":
    main()
