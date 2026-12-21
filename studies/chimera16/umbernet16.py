"""Static route angles, movement and support for each candidate combatant.

At the pause approximate travel to an open line on a stationary opponent.
Use both directed angles in the 22 unused history slots of Tarn navigation.
For assist, retain each angle and add the most favorable opening for another
living teammate facing the same target, excluding the focal player. Include
aim, readiness, earlier approach and exposure of that teammate. Compare
against misassigned opponents, stale and reversed approach, another living
ally's probe and removing actor communication. Single, local and clock
retain North's architecture and weighting controls. Direct fits the same
inputs as assist with first-kill loss only. All inputs are spectator data.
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
from islegrid16 import I, J
from northnet16 import prepare
from shoalgrid16 import REV
from shoalnet16 import SPLITS, STEPS, one
from tarnwave16 import data as source
from tarnwave16 import design as baseline

MAIN = ("angle", "assist", "direct")
TEST = ("speedless", "earlier", "reversed", "incorrect", "misplace", "single", "clock", "local")


def path(split, key):
    return OUT / f"umbernet-{split}-{key}-local.npz"


def data():
    z, b = source()
    with np.load(OUT / "tarnroute-rays-local.npz") as f:
        for k in ("r", "valid"):
            np.testing.assert_array_equal(f[k], z[k])
        b["rays"] = f["probe"]
    live = z["valid"].reshape(-1, 10, 5).any(2)
    peer = rotate(live)
    b["moved"] = I * 5 + peer[:, J] % 5
    return z, b


def allies(z, p):
    near, speed, sight = p[:, :, 0], p[:, :, 2], p[:, :, 3]
    ready = z["base"][:, :, 16]
    threat = near[:, REV]
    ally = np.stack([near, near * ready, sight, near * ready * (1 - threat), speed], 2)
    a = ally.reshape(len(p), 2, 5, 5, -1)
    # Top two values supply the maximum after excluding each actor.
    top = np.partition(a, -2, axis=2)[:, :, -2:, :, :]
    best = np.where(a == top[:, :, 1:2], top[:, :, :1], top[:, :, 1:2])
    vals = best.reshape(ally.shape) * z["valid"][:, :, None]
    assert not vals[~z["valid"]].any()
    return vals


def attach(v, u):
    cue = np.concatenate([u, u[:, REV]], axis=2).astype("f")
    assert cue.shape == v["cue"].shape and np.isfinite(cue).all()
    assert not cue[~v["valid"]].any()
    return dict(v, cue=cue)


def design(z, b, key):
    v = baseline(z, b, "nav")
    valid = z["valid"][:, :, None]
    row = np.arange(len(valid))[:, None]
    p = b["rays"]
    if key == "incorrect":
        p = p[row, b["order"]] * valid
    if key in ("speedless", "earlier", "reversed"):
        p = p.copy()
        p[:, :, 2] = {"speedless": p[:, :, 0] * 0, "earlier": p[:, :, 4], "reversed": -p[:, :, 2]}[key]
        if key == "reversed":
            p[:, :, 6] = p[:, :, 7]
        else:
            near = p[:, :, 0]
            rate = p[:, :, 2] / near.clip(min=1e-6)
            p[:, :, 6] = np.minimum(1, near ** (290 / 180) * np.exp(rate.clip(-10, 10) * 125 / 180))
    match = p[:, :, [0, 1, 2, 3, 5, 6]]
    mates = allies(z, p)
    if key == "misplace":
        mates = mates[row, b["moved"]] * valid
    if key == "angle":
        mates = np.zeros_like(mates)
    return attach(v, np.concatenate([match, mates], 2))


def train(z, b, key, split):
    start = time.monotonic()
    data = prepare(design(z, b, key), key, split)
    use = data[1].any(0)
    out = {"r": z["r"][use]}
    runs = [one(data, key, seed) for seed in SEEDS]
    for k, step in enumerate(STEPS):
        p = np.stack([v[k] for v in runs]).mean(0)
        assert np.isfinite(p).all() and p.min() >= 0 and p[:, :4].sum((1, 2)).max() <= 1.00001
        assert not (p * ~z["valid"][use, None]).any()
        assert p[:, 4:].sum((1, 2)).max() <= 1.00001
        out["p" + str(step)] = p[:, :4]
        if key != "direct":
            out["hit" + str(step)] = p[:, 4:]
    np.savez(path(split, key), **out)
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
    z, b = data()
    for split in [args.split] if args.split else SPLITS:
        for key in [args.model] if args.model else MAIN + (TEST if split == "strict" else ()):
            train(z, b, key, split)
