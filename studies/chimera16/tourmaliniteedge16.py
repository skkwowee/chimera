"""Tourmalinite. Which messages carry useful information after damage?

Keep role features and estimated screens fixed. Compare learned
forecasts when actor updates average live allies and rivals equally
versus using personal ally distance, rival threat or both. Past uses
the injury-time graph at every clock. The roster is fixed within the
window. Compare disconnected message passing with retained contextual
features. Strict-only swaps and channel ablations test assignment.
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from ilmeniteten16 import indices
from tourmalinitenet16 import SEEDS, SPLITS, features, fit, load, targets, tensor, transfer

MAIN = ("mean", "ally", "rival", "past", "solo")
TEST = ("shift", "reassign", "noally", "norival", "quarter")
CACHE = Path("/dev/shm") if Path("/dev/shm").is_dir() else Path.cwd() / "outputs/chimera16"


def path(s, k):
    return CACHE / f"tourmaliniteedge-{s}-{k}-local.npz"


def clock(z, t):
    m = z["age"] >= t
    ix = pd.MultiIndex.from_arrays([z[k] for k in ("r", "tick", "v", "age")])
    need = pd.MultiIndex.from_arrays([z[k] for k in ("r", "tick", "v")] + [np.minimum(t, z["age"])])
    idx = ix.get_indexer(need)
    assert idx.min() >= 0
    np.testing.assert_array_equal(z["ten_live"][idx], z["ten_live"])
    np.testing.assert_array_equal(z["age"][idx][m], np.full(m.sum(), t))
    return z["graph"][idx]


def graphs(z):
    g = z["graph"]
    a, b = np.split(g, 2, axis=1)

    def uniform(q):
        m = (q > 0).astype("f")
        return m / m.sum(2, keepdims=True).clip(1)

    u, v = uniform(a), uniform(b)
    peer = indices(z["ten_live"])
    idx = np.arange(len(g))[:, None, None]
    shift = b[idx, np.arange(10)[None, :, None], peer[:, None, :]] * z["ten_live"][:, None]
    swap = b[np.arange(len(g))[:, None], peer]

    def join(a, b):
        return np.concatenate([a, b], 1)

    out = dict(
        ally=join(a, v),
        rival=join(u, b),
        mean=join(u, v),
        past=clock(z, 0),
        quarter=clock(z, 16),
        solo=g,
        shift=join(a, shift),
        reassign=join(a, swap),
        noally=join(0 * a, b),
        norival=join(a, 0 * b),
    )
    for k, w in out.items():
        if k not in ("noally", "norival"):
            np.testing.assert_allclose(w.sum(2), g.sum(2), atol=2e-6)
    return out


def main():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = transfer(load())
    m = z["age"] == 32
    bank = graphs(z)
    x = tensor(features(z, "route"))
    args = (
        tensor(z["ten_live"]),
        tensor(np.arange(10)[None, :] // 5 == z["side"][:, None]),
        tensor(np.concatenate([z["ten_y"], z["go"]], 2).astype("f")),
        tensor(z["win"].astype("f")),
        tensor(targets(z)),
    )
    for s in SPLITS:
        te = z["test_" + s] & m
        valid = te.any(1)
        split = z["train_" + s][valid], te[valid]
        for key in MAIN + (TEST if s == "strict" else ()):
            start = time.monotonic()
            g = tensor(bank[key])
            p = torch.stack([fit(x, g, *args, split, key, seed) for seed in SEEDS]).cpu().numpy()
            assert np.isfinite(p).all() and p.shape == (len(SEEDS), m.sum(), 352)
            np.savez(path(s, key), r=z["r"][m], tick=z["tick"][m], v=z["v"][m], pred=p)
            print(s, key, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    main()
