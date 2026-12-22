"""Post hoc test of two-window trade prediction after Tupelo.

Add the current and projected target points to Salal Motion with the same
training, actor controls and checkpoints. Local also removes the pooled
team message from the helper head. All clocks at +16. Development only.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import time

import numpy as np
import torch
from history16 import OUT
from salalnet16 import FILE, SEEDS, SPLITS, development, fit, folds, inputs, tensor
from salalpath16 import PATHS
from tupelonet16 import BANK, block

MAIN = ("body", "center", "local")


def path(s, key):
    return OUT / f"tupeloplus-{s}-{key}-local.npz"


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
    x, *rest = inputs(t, "full")
    with np.load(BANK) as f:
        np.testing.assert_array_equal(t["e"], f["e"])
        ray = f["ray5"]
    x = torch.cat([x, tensor(h["motion5"])], -1)
    for s in SPLITS:
        split = folds(d, t["r"], s)
        for key in MAIN:
            ts = time.monotonic()
            v = np.zeros((len(x), 10, 48), "f")
            v[:, :5] = block(ray, key == "center").reshape(len(x), 5, 48)
            inp = torch.cat([x, tensor(v)], -1)
            p = (
                torch.stack([fit(inp, *rest, split, "local" if key == "local" else "full", seed) for seed in SEEDS])
                .mean(0)
                .cpu()
                .numpy()
            )
            assert np.isfinite(p).all() and p.min() > -1.0e-6 and p.max() <= 1.000001
            for a, b in ((0, 6), (6, 12), (12, 16)):
                np.testing.assert_allclose(p[:, a:b].sum(1), 1, atol=2e-6)
            assert not p[:, :5][~rest[2].cpu().numpy()].any()
            np.savez(path(s, key), r=t["r"], e=t["e"], pred=p)
            print(s, key, round(time.monotonic() - ts, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    main()
