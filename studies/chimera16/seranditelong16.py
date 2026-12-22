"""Serandite. Does added support also help at two seconds?
Keep the same six projected horizons ending at one second.
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import time

import numpy as np
from seranditecover16 import support
from seranditenet16 import ROOT, development, fit, g, outcomes, prepare, tensor, torch

FILE = ROOT / "seranditelong-support-local.npz"


def main():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    inputs, z = prepare()
    make = support(inputs, z)
    first, dead = outcomes(z, 128)
    z["labels"][:, :, 3] = dead
    y = tensor(z["labels"].astype("f"))
    save = {k: z[k] for k in ("r", "t", "u")}
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for name in ("pair", "joint", "wrong"):
            if split != "strict" and name == "wrong":
                continue
            x = make(name)
            p = np.mean([fit(x, y, tensor(first), tr, te, seed, "chain") for seed in (761, 762)], 0)
            assert np.isfinite(p).all()
            np.testing.assert_allclose(p[:, :11].sum(1), 1, atol=1e-6)
            save[split + "_" + name] = p
            print(
                split,
                name,
                round(time.monotonic() - start, 2),
                ((p[:, :11] - np.eye(11)[first]) ** 2).sum(1).mean(),
                flush=True,
            )
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
