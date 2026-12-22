"""Serandite. Direct win and multi-task controls with identical pair features.
Field win is T-side, converted to shooter side after training.
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import time

import numpy as np
from bustamitefield16 import fit
from seranditenet16 import ROOT, development, equipment, g, outcomes, prepare, tensor, torch

FILE = ROOT / "seranditedirect-win-local.npz"


def main():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    inputs, z = prepare()
    x = equipment(inputs, z)("ready")
    side = z["u"] < 5
    y = np.where(side, z["win"], 1 - z["win"])
    assert (y == d.win.to_numpy()[z["r"]]).all()
    w = tensor(y.astype("f"))
    save = {k: z[k] for k in ("r", "t", "u")}
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for h in (0, 64, 128, 256, 512):
            target = z["labels"].astype("f")
            target[:, :, 3] = outcomes(z, h)[1]
            p = np.mean([fit(x, tensor(target), w, tr, te, seed, h > 0)[:, -1] for seed in (761, 762)], 0)
            assert np.isfinite(p).all()
            save[split + "_" + str(h)] = np.where(side, p, 1 - p)
            print(split, h, round(time.monotonic() - start, 2), ((p - y) ** 2).mean(), flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
