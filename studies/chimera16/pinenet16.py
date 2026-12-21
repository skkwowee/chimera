"""Train Oak pressure transitions with utility, loadouts and bounded approach.

The five-second labels, burden of predicting a 15s outcome and the
evaluation splits stay unchanged. All changes use inputs through pause.
Straight and raw alter the basic approach inputs, retaining the same
auxiliary path and response channels. Bare keeps all new blocks at zero
and uses the original rates. Strip drops just the owned weapon and kit
block. Belt drops utility stock and expenditure. Team replaces added
inventory blocks by the surviving side's mean, peer cycles them among
those survivors. Earlier replaces inventory timing, lag and swap change
cue history and response. Primary uses inverse square root of training
round length, round uses inverse training length. Pure uses the same
inputs but trains solely for the final six outcomes. Development only.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import argparse
import time

import numpy as np
import torch
from estuarynet16 import SEEDS
from gapfresh16 import rotate
from history16 import OUT
from oaknet16 import SPLITS, one, read, setup
from pineearly16 import read_pine
from pinegrid16 import FILE

MAIN = ("joint", "round", "pure", "strip")
TEST = ("bare", "raw", "straight", "peer", "team", "earlier", "belt", "lag", "swap", "quiet", "no_path")


def path(split, key):
    return OUT / f"pinenet-{split}-{key}-local.npz"


def inputs():
    z = read()
    with np.load(FILE) as f:
        data = dict(f)
    np.testing.assert_array_equal(z["r"], data["r"])
    r, v = read_pine()
    np.testing.assert_array_equal(z["r"], r)
    assert v.shape == (len(r), 10, 20) and not v[~z["live"]].any()
    np.testing.assert_array_equal(v[:, :, 1], data["hand"][:, :, 8])
    assert v[:, :, 2:11].sum() > 0
    data["owned"] = v[:, :, :11].astype("f")
    return z, data


def design(z, a, key):
    live = z["live"]
    raw = key in ("raw", "bare", "no_path")
    path = z["move"] if raw else a["line" if key == "straight" else "safe"]
    extra = a["extra"] * (key not in ("bare", "no_path"))
    stock = a["earlier" if key == "earlier" else "stock"] * (key != "belt")
    hand = a["hand"]
    kit = a["owned"] * (key != "strip")
    equipment = np.concatenate([stock, hand, kit], 2)
    if key == "team":
        mean = equipment.reshape(len(live), 2, 5, -1).sum(2) / live.reshape(len(live), 2, 5).sum(2)[:, :, None]
        equipment = np.repeat(mean.astype("f"), 5, axis=1) * live[:, :, None]
    if key == "peer":
        equipment = equipment[np.arange(len(live))[:, None], rotate(live)] * live[:, :, None]
    react = a[{"lag": "reactold", "swap": "reactother"}.get(key, "react")] * (key not in ("quiet", "no_path"))
    new = np.concatenate([extra, equipment, react], 2) * (key != "bare")
    assert not new[~live].any()
    return dict(z, base=np.concatenate([z["base"], new], 2), move=path)


def run(z, a, split, key):
    start = time.monotonic()
    prep = setup(design(z, a, key), key, split)
    mask = prep[1].any(0)
    runs = [one(prep, key, seed) for seed in SEEDS]
    out = {k: np.stack([u[k] for u in runs]).mean(0) for k in runs[0]}
    for k, v in out.items():
        assert np.isfinite(v).all() and v.min() >= 0 and v.max() <= 1
        if k != "actor":
            np.testing.assert_allclose(v.sum(-1) if k == "byfight" else v.reshape(len(v), -1).sum(1), 1.0, atol=1e-6)
    if key != "pure":
        np.testing.assert_allclose(out["chain"].sum(2), out["cross"].sum(1), atol=1e-6)
        assert not out["actor"][~z["live"][mask]].any()
    np.savez(path(split, key), r=z["r"][mask], **out)
    print(
        split,
        key,
        round(time.monotonic() - start, 2),
        "s",
        torch.cuda.max_memory_allocated() // 2**20,
        "MiB",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--model", choices=MAIN + TEST)
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), torch.__version__, flush=True)
    z, a = inputs()
    for split in [args.split] if args.split else SPLITS:
        for key in [args.model] if args.model else MAIN + (TEST if split == "strict" else ()):
            run(z, a, split, key)
