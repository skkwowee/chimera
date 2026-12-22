"""Vesuvianite. Does a short gun report help a projection model?

Use the same 20,409 injury decisions for training and 3699 at +32
for evaluation. Keep the normal through-clock, coarse sound inputs
and all exposure probes in the primary arms. Blank adds no new
channels. Count adds only short-range timing and presence. Nearby
adds alignment changes and overlap with expected exposure, computed
from anonymous sectors. Each sector can match multiple opponents.
This uses spectator geometry as well as unreliable audio estimates.
"""

import time

import numpy as np
import torch
from ilmeniteten16 import indices
from vesuvianitesound16 import BANK, J, wrap
from vesuvianitewalk16 import CACHE, SEEDS, SPLITS, bank, fit, prepared, targets, tensor

MAIN = ("nearby", "empty")
TEST = ("count", "rotated", "peer", "steps", "broad", "frozen")


def path(s, k):
    return CACHE / f"vesuvianiteear-{s}-{k}-local.npz"


def load():
    z = bank()
    with np.load(BANK) as f:
        for k in ("r", "tick", "v", "age"):
            np.testing.assert_array_equal(z[k], f[k])
        z.update(dict(f))
    return z


def extras(z, k):
    mask = z["broad" if k == "broad" else "near"][:, :, int(k != "steps")]
    # Keep the best alignment across all occupied 30 degree sectors.
    a = np.arange(12) * 30 + (90 if k == "rotated" else 0)
    spin = wrap(z["yaw"][:, :, None] - z["start"])
    orig = np.exp(-np.abs(wrap(a)) / 28)
    p0 = (orig * mask).max(3)
    align = (np.exp(-np.abs(wrap(a - spin[..., None])) / 28) * mask).max(3)
    if k == "frozen":
        align = p0
    possible = z["fresh"][:, np.arange(10)[:, None], J, 2]
    here = z["here"][:, np.arange(10)[:, None], J, 2]
    # Bin and bearing test among all five foes, without emitter IDs.
    turns = wrap(z["bearing"][:, :, :, None] - z["start"][:, :, None, :] - (90 if k == "rotated" else 0))
    q = np.floor((turns + 15) / 30).astype(int) % 12
    match = np.take_along_axis(mask.transpose(0, 1, 3, 2), q, axis=2)
    exposure = (match * possible[..., None]).max(2)
    increase = (match * (possible - here)[..., None]).max(2)
    linked = np.concatenate([p0, align, align - p0, exposure, increase, align * exposure], 2)
    if k == "count":
        linked[:] = 0
    out = np.concatenate([mask.sum(3), mask.any(3), linked], 2).astype("f")
    if k == "empty":
        out[:] = 0
    if k == "peer":
        out = out[np.arange(len(out))[:, None], indices(z["ten_live"])]
    return out


def inputs(z, k):
    u, e = prepared(z, "silent" if k == "silent" else "fresh")
    return torch.cat([u, tensor(extras(z, k))], 2), e


def run():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = load()
    m = z["age"] == 32
    args = (
        tensor(z["valid"]),
        tensor(z["edge_y"].astype("f")),
        tensor(z["graph"]),
        tensor(z["ten_live"]),
        tensor(np.arange(10)[None, :] // 5 == z["side"][:, None]),
        tensor(np.concatenate([z["ten_y"], z["go"]], 2).astype("f")),
        tensor(z["win"].astype("f")),
        tensor(targets(z)),
    )
    for s, choices in [(s, MAIN) for s in SPLITS] + [("strict", TEST)]:
        te = z["test_" + s] & m
        valid = te.any(1)
        for key in choices:
            start = time.monotonic()
            ages = dict(single=[32], initial=[0], early=[16], recent=[16, 32]).get(key, [0, 16, 32])
            tr = z["train_" + s] & np.isin(z["age"], ages)
            split = tr[valid], te[valid]
            x, rel = inputs(z, key)
            p = torch.stack([fit(x, rel, *args, split, key, seed) for seed in SEEDS]).cpu().numpy()
            assert np.isfinite(p).all() and p.shape == (len(SEEDS), m.sum(), 652)
            np.testing.assert_allclose(p[:, :, :11].sum(2), 1.0, atol=2.0e-6)
            assert not p[:, :, :10][:, ~z["ten_live"][m]].any()
            np.savez(path(s, key), r=z["r"][m], tick=z["tick"][m], v=z["v"][m], pred=p)
            print(s, key, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    run()
