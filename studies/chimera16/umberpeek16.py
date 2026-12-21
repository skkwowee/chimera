"""Which nearby potential firing lines are likely to matter?

Choose 24 short lateral and radial displacements for each actor from
the current position, with floor, reach and obstruction tests. The
opponent stands still. Score each possible opening from both ends of
the displacement with current aim and readiness. All features use the
pause or earlier events. The online feasibility of a move and enemy
awareness are unknown. These are development spectator probabilities.

Scan retains the fraction of static and smoke-screened opportunities
at each radius, nearest angle, each alignment and ready alignment.
Drive retains screened fractions, nearest angle, ready alignments,
joint readiness, projected advance, movement-weighted ready alignments
and distance to an opening on the longer route. Direct uses Drive's
inputs without supervision of damage, trades or survival.

Stone and screen isolate the three fractions. Still, forward, backward
and earlier only vary which movement reaches a clear endpoint, keeping
readiness and the longer route. Incorrect rotates the shifting player.
Echo adds a possible cue before movement, prior uses old responses
and replace uses a different living teammate's responses.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import argparse
import time

import numpy as np
import torch
from estuarynet16 import SEEDS
from history16 import OUT
from northnet16 import prepare
from shoalnet16 import SPLITS, STEPS, one
from tarnwave16 import design as baseline
from umbernet16 import attach
from umbernet16 import data as original

MAIN = ("scan", "drive", "direct")
TEST = ("stone", "screen", "still", "forward", "backward", "earlier", "incorrect", "echo", "prior", "replace")


def path(split, key):
    return OUT / f"umberpeek-{split}-{key}-local.npz"


def data():
    z, b = original()
    with np.load(OUT / "umberline-local.npz") as f:
        for k in ("r", "valid"):
            np.testing.assert_array_equal(f[k], z[k])
        b["open"] = f["probe"]
    assert b["open"].shape == (*z["valid"].shape, 17)
    return z, b


def design(z, b, key):
    v = baseline(z, b, "nav")
    p = b["open"]
    route = b["rays"][:, :, 0]
    if key == "incorrect":
        row = np.arange(len(p))[:, None]
        p = p[row, b["order"]] * z["valid"][:, :, None]
    a = np.zeros_like(p[:, :, :11])
    if key == "scan":
        a = p[:, :, :11]
    elif key in ("stone", "screen"):
        a[:, :, :3] = p[:, :, :3] if key == "stone" else p[:, :, 3:6]
    else:
        a[:, :, :7] = p[:, :, [3, 4, 5, 6, 9, 10, 11]]
        a[:, :, 10] = route
        if key != "still":
            a[:, :, 7] = p[:, :, {"backward": 13, "earlier": 14}.get(key, 12)]
        if key in ("echo", "replace", "prior"):
            cues = b[{"replace": "swap", "prior": "prior"}.get(key, "react")]
            a[:, :, 8] = cues[:, :, :4].any(2) * p[:, :, 12]
            a[:, :, 9] = (cues[:, :, 9] + cues[:, :, 10]) * p[:, :, 6]
        elif key in ("drive", "direct", "incorrect"):
            a[:, :, 8:10] = p[:, :, 15:17]
    return attach(v, a)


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
