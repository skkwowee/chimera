"""Wollastonite. Refit the trade model after removing cue groups.

All use the same development folds, seeds and width. Silent removes
prior shot and step emissions, not other signs of contact. Steps and
Shots separately remove those channels. Damage removes directed
damage and each player's incoming and outgoing damage and kills.
Utility keeps only wall rays and drops flash and all projected
smoke-adjusted lines. Aim removes both headings while retaining
line geometry. Heading here means angular alignment. No evidence
of actual perception. These are predictive ablations.
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import time

import numpy as np
from wollastonitetrade16 import FILE as TRADE
from wollastonitetrade16 import ROOT, development, fit, g, labels, prepare, tensor, torch

FILE = ROOT / "wollastonitecontrol-cues-local.npz"


def main():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    inputs, z = prepare()
    save = labels(z)
    save.update({k: z[k] for k in ("r", "t", "u")})
    with np.load(TRADE) as f:
        for k, v in save.items():
            np.testing.assert_array_equal(v, f[k])
    y = tensor(np.c_[save["first"], save["reply"]].astype(np.int64))
    base = inputs["stride"]
    assert base.shape[-1] == 58
    steps = [13, 27]
    shots = [9, 23]
    variants = dict(
        steps=steps,
        shots=shots,
        silent=steps + shots,
        damage=[10, 11, 12, 24, 25, 26, 31, 38],
        utility=[5, 19, 33, 34, 40, 41, 54, 55, 56, 57],
        aim=[29, 30, 36, 37],
    )
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for name, remove in variants.items():
            if split != "strict" and name in ("silent", "utility"):
                continue
            x = base.clone()
            x[:, :, remove] = 0
            p = np.mean([fit(x, y, tr, te, seed, "paired") for seed in (761, 762)], 0)
            assert np.isfinite(p).all()
            np.testing.assert_allclose(p[:, :51].sum(1), 1, atol=1e-6)
            save[split + "_" + name] = p
            print(
                split,
                name,
                round(time.monotonic() - start, 2),
                ((p[:, 51:61].sum(1) - (save["reply"] > 0).astype(float)) ** 2).mean(),
                flush=True,
            )
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
