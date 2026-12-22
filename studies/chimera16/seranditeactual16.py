"""Serandite. Direct ten-player control for true replies.
Fit Field to the reply indicator with and without two-second casualty
and short damage supervision. Keep pair features identical to Chain.
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import time

import numpy as np
from bustamitefield16 import fit
from seranditeaudit16 import replies
from seranditenet16 import ROOT, development, equipment, g, outcomes, prepare, tensor, torch

FILE = ROOT / "seranditeactual-trade-local.npz"


def main():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    inputs, z = prepare()
    x = equipment(inputs, z)("ready")
    first, dead = outcomes(z, 128)
    y = replies(z, first)[-1].astype("f")
    target = z["labels"].astype("f")
    target[:, :, 3] = dead
    save = {k: z[k] for k in ("r", "t", "u")}
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for h in (0, 1):
            p = np.mean([fit(x, tensor(target), tensor(y), tr, te, seed, h > 0)[:, -1] for seed in (761, 762)], 0)
            assert np.isfinite(p).all()
            save[split + "_" + str(h)] = p
            print(split, h, round(time.monotonic() - start, 2), ((p - y) ** 2).mean(), flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
