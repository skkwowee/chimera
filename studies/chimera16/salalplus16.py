"""Salal supplemental GPU fits. Test projected helper access at both clocks.

Append three future geometry probes to the same player encoder. Compare
forward with fixed helpers and reverse motion at matched width and time.
Additional controls exchange the moving slot, use prior headings and
hold the opposing shooter still. Same development folds and seeds.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import time

import numpy as np
import torch
from history16 import OUT
from salalnet16 import FILE, SEEDS, SPLITS, development, fit, folds, inputs, tensor
from salalpath16 import PATHS

MAIN = ("motion", "hold", "reverse", "motion0", "hold0")
TEST = ("wrong", "prior", "anchor", "reverse0")


def path(s, key):
    return OUT / f"salalplus-{s}-{key}-local.npz"


def main():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    with np.load(FILE) as f:
        t = dict(f)
    with np.load(PATHS) as f:
        h = dict(f)
    np.testing.assert_array_equal(h["e"], t["e"])
    d = development()[0]
    base = {k: inputs(t, k) for k in ("start", "full")}
    for s in SPLITS:
        split = folds(d, t["r"], s)
        for key in MAIN + (TEST if s == "strict" else ()):
            ts = time.monotonic()
            start = key.endswith("0")
            x, *rest = base["start" if start else "full"]
            field = key.removesuffix("0") + ("3" if start else "5")
            inp = torch.cat([x, tensor(h[field])], -1)
            p = torch.stack([fit(inp, *rest, split, "full", seed) for seed in SEEDS]).mean(0).cpu().numpy()
            assert np.isfinite(p).all() and p.min() > -1.0e-6 and p.max() <= 1.000001
            for a, b in ((0, 6), (6, 12), (12, 16)):
                np.testing.assert_allclose(p[:, a:b].sum(1), 1, atol=2e-6)
            assert not p[:, :5][~rest[2].cpu().numpy()].any()
            np.savez(path(s, key), r=t["r"], e=t["e"], pred=p)
            print(s, key, round(time.monotonic() - ts, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    main()
