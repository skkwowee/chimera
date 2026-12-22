"""Vesuvianite. Project nine possible positions at every injury age.

Include each pause at injury, 16 ticks and 32 ticks. A first
injury need not reach the later risk sets. Keep all times of each
demo in the same development fold. For a missing earlier pose
the projection has no directional bias. Fresh projects the most
recent 16 ticks and walk projects 32. Blend averages the projected
rays before extracting per-player summaries. Rotate reassigns
the fresh projection among live teammates. Test ages separately.
All projections use spectator-only data, never player advice.
"""

import time

import numpy as np
import torch
from scapolitewalk16 import CACHE, SEEDS, SPLITS, fit, inputs, load, targets, tensor, transfer

MAIN = ("fresh", "here", "walk", "rotate")
TEST = ("flat", "reverse", "blend", "silent", "motion", "solo")


def path(s, k):
    return CACHE / f"vesuvianitewalk-{s}-{k}-local.npz"


def bank():
    z = transfer(load())
    with np.load(CACHE / "vesuvianiteview-safe-local.npz") as f:
        for k in ("r", "tick", "v", "age"):
            np.testing.assert_array_equal(f[k], z[k])
        np.testing.assert_array_equal(f["live"], z["ten_live"])
        z.update(dict(f))
    z["blend"] = (z["fresh"] + z["walk"]) / 2
    return z


def prepared(z, key):
    if key == "blend":
        return inputs(dict(z, walk=z["blend"]), key)
    if key in ("walk", "fresh", "flat", "here", "reverse"):
        return inputs(z, key)
    return inputs(dict(z, walk=z["fresh"]), key)


def save(z, file, p):
    late = z["age"] == 32
    early = p[:, ~late]
    pair = early[:, :, 352:].mean(0).reshape(-1, 10, 5, 6)
    np.savez(
        file,
        r=z["r"][late],
        tick=z["tick"][late],
        v=z["v"][late],
        pred=p[:, late],
        prior=early[:, :, :111],
        hit=pair[..., 1],
        safe=pair[..., 3],
        early_r=z["r"][~late],
        early_age=z["age"][~late],
        early_v=z["v"][~late],
        early_tick=z["tick"][~late],
    )


def run():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = bank()
    m = np.ones(len(z["r"]), dtype=bool)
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
            x, rel = prepared(z, key)
            p = torch.stack([fit(x, rel, *args, split, key, seed) for seed in SEEDS]).cpu().numpy()
            assert np.isfinite(p).all() and p.shape == (len(SEEDS), m.sum(), 652)
            np.testing.assert_allclose(p[:, :, :11].sum(2), 1.0, atol=2.0e-6)
            assert not p[:, :, :10][:, ~z["ten_live"][m]].any()
            save(z, path(s, key), p)
            print(s, key, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    run()
