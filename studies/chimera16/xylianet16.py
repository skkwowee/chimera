"""Xylia. Personal lethal contact when both players have room to move.

The strict development primary is Willowfin's eleven-way Brier for
first opposing firearm kill or death of a living player outside the
injury pair at +64..192. Compare Both against Solo at fixed width.
Solo adds two bands of one-mover opportunities to Willowfin. Both
additionally moves both sides. Direct uses a single distribution over
time and direction rather than separate early and conditional late
predictions. All estimates are made at impact. Other controls retain
the original edge history and Willowfin navigation unless specified.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import time

import numpy as np
import torch
from gapfresh16 import rotate
from history16 import OUT, development
from willowfinnet16 import BANK, EARLY, FILE, REV, SEEDS, SPLITS, START, K, V, features, fit, labels, splits, tensor
from xyliabank16 import BANK as ROUTE

MAIN = ("both", "solo", "direct")
TEST = ("base", "near", "distant", "heading", "only", "swap", "nosound", "local")


def path(s, key):
    return OUT / f"xylianet-{s}-{key}-local.npz"


def extra(t, route, key):
    q = route.copy()
    if key == "solo":
        q[..., 6:] = 0
    if key == "base":
        q.fill(0)
    if key == "near":
        q[:, :, 1] = 0
    if key == "distant":
        q[:, :, 0] = 0
    if key == "heading":
        q[..., [3, 4, 5, 9, 10, 11, 13, 14, 15]] = 0
    if key == "only":
        q[..., 6:12] = 0
    if key == "swap":
        v = rotate(t["live"])[:, K]
        q[..., 6:] = q[np.arange(len(q))[:, None], 5 * V + v % 5, :, 6:]
    flat = q.reshape(len(q), 50, -1)
    return tensor(np.concatenate([flat, flat[:, REV]], -1))


def inputs(t, u, b, route, key):
    x, e, z, live, op = features(t, u, b, key)
    return x, torch.cat([e, extra(t, route, key)], -1), z, live, op


def data():
    with np.load(FILE) as f:
        t = dict(f)
    with np.load(START) as f:
        u = dict(f)
    with np.load(EARLY) as f:
        h = dict(f)
    with np.load(BANK) as f:
        b = dict(f)
    with np.load(ROUTE) as f:
        np.testing.assert_array_equal(f["e"], t["e"])
        route = f["routes"]
    for obj in (u, h, b):
        np.testing.assert_array_equal(obj["e"], t["e"])
    return t, u, b, route, h


def main():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    t, u, b, route, h = data()
    d = development()[0]
    target = labels(t, b, h)
    for s in (*SPLITS, "clean"):
        split = splits(d, t, s)
        prior = tensor(u[s])
        for key in MAIN + (TEST if s == "strict" else ()):
            ts = time.monotonic()
            args = inputs(t, u, b, route, key)
            p = torch.stack([fit(args, target, prior, split, key, seed) for seed in SEEDS]).mean(0).cpu().numpy()
            assert p.shape == (len(t["r"]), 541) and np.isfinite(p).all()
            q = p[:, :-1].reshape(-1, 10, 54)
            live = t["live"]
            assert not q[~live].any()
            for a, c in [(0, 21), (21, 42), (42, 45), (45, 49), (49, 53)]:
                np.testing.assert_allclose(q[:, :, a:c].sum(-1), live, atol=2.0e-6)
            np.savez(path(s, key), e=t["e"], r=t["r"], pred=p)
            print(s, key, round(time.monotonic() - ts, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    main()
