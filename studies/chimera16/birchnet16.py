"""All-player projected exposure, directed assistance and counterfire.

Augment Umber Drive with time-specific clear shooting lanes. For each
of 50 ordered pairs, compare simultaneous motion with stopping one actor,
the closest-aim opportunities among other ready teammates, overlap in
their timing, and the possible return line after an enemy shoots. Each
player gets the same encoder. These are spectator estimates. Current
smoke, map collision and gun and flash clocks cannot establish perception.

Blank holds the new inputs at zero. Line retains timing and opportunities
without assist or cues. Sync includes support. Direct fits Sync for the
first gun kill without damage, trade or survival supervision. Reverse,
rotate, clear and lock respectively reverse projections, permute actors,
omit smoke from these probes or freeze readiness. Late offsets allied
availability by two time steps. Hear adds earlier signals and subsequent
motion. Prior and swap change those extra cue histories. Cue timing uses
two adjacent half-second intervals, with the earlier one for detections.

Fit first damage and death competing hazards with North and Shoal. For
the second pass, use the Larch conditional model with the same held
opener as Vale. That separate refit uses the same new lanes on top of
Vale's inputs. Every panel is development only.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import argparse
import time

import numpy as np
import torch
from birchgrid16 import CACHE
from estuarynet16 import SEEDS
from history16 import OUT
from islegrid16 import I
from northnet16 import prepare
from shoalgrid16 import REV
from shoalnet16 import SPLITS, STEPS, one
from umberpeek16 import data, design
from valenet16 import design as answer
from valenet16 import inputs
from valenet16 import train as second

MAIN = ("line", "sync", "direct")
TEST = ("blank", "reverse", "rotate", "clear", "lock", "late", "hear", "prior", "swap", "single")
AGAIN = ("sync", "line")
MORE = ("blank", "late", "reverse", "rotate")


def path(s, k):
    return OUT / f"birchnet-{s}-{k}-local.npz"


def after(s, k):
    return OUT / f"birchreply-{s}-{k}-local.npz"


def extra(z, b):
    with np.load(CACHE) as f:
        for k in ("r", "valid"):
            np.testing.assert_array_equal(f[k], z[k])
        b.update(grid=f["probe"], active=f["ready"][:, I])
    return z, b


def peers(x):
    # Each maximum leaves out this specific actor. Reduce over
    # the five allied slots, separately by opposing slot and time.
    q = x.reshape(len(x), 2, 5, 5, 4)
    top = np.partition(q, -2, axis=2)[:, :, -2:]
    return np.where(q == top[:, :, 1:2], top[:, :, :1], top[:, :, 1:2]).reshape(x.shape)


def lanes(z, b, key):
    valid = z["valid"]
    if key == "blank":
        return np.zeros((*valid.shape, 40), "f")
    idx = 3 if key == "reverse" else 0
    view = b["grid"]
    ready = b["active"] if key != "lock" else z["base"][:, :, 16, None]
    wall = int(key != "clear")
    discount = np.array([1.0, 0.9, 0.7, 0.45], "f")

    def chance(k):
        open_ = view[:, :, k, :, wall].astype("f")
        align = view[:, :, k, :, 2].astype("f") / 255
        return open_, open_ * align, open_ * ready * (0.15 + 0.85 * align)

    def best(x):
        return (x * discount).max(2)

    lane, angle, p = chance(idx)
    hit = best(p)
    hold = best(chance(1)[2])
    push = best(chance(2)[2])
    other = peers(p)
    if key == "late":
        other = np.roll(other, 2, axis=2)
    mate = best(other)
    enemy = p[:, REV]
    signal = b[key if key in ("prior", "swap") else "react"]
    weight = np.maximum(hit, 0.4 * best(lane))
    y = np.stack(
        [
            lane[:, :, 0],
            lane[:, :, 1],
            lane[:, :, 2],
            lane[:, :, 3],
            best(angle),
            hit,
            best(p * enemy),
            hold,
            push,
            best(lane) * (1 - z["base"][:, :, 13]),
            mate,
            best(other * p),
            best(other * enemy),
            best(other * (1 - p)),
            weight * signal[:, :, 0],
            weight * signal[:, :, 1],
            weight * signal[:, :, 2],
            weight * signal[:, :, 3],
            weight * signal[:, :, 8],
            weight * (signal[:, :, 9] + signal[:, :, 10]),
        ],
        2,
    )
    y *= valid[:, :, None]
    if key == "line":
        y[:, :, 10:] = 0
    elif key not in ("hear", "prior", "swap"):
        y[:, :, 14:] = 0
    if key == "rotate":
        y = y[np.arange(len(y))[:, None], b["order"]] * valid[:, :, None]
    out = np.concatenate([y, y[:, REV]], 2).astype("f")
    assert np.isfinite(out).all() and not out[~valid].any()
    return out


def train(z, b, s, key, reply):
    start = time.monotonic()
    v = answer(z, b, "drive") if reply else design(z, b, "drive")
    v["base"] = np.concatenate([v["base"], lanes(z, b, key)], 2)
    if reply:
        second(v, s, key, output=after)
        return
    batch = prepare(v, key, s)
    use = batch[1].any(0)
    result = dict(r=z["r"][use])
    runs = [one(batch, key, seed) for seed in SEEDS]
    for k, step in enumerate(STEPS):
        p = np.mean([v[k] for v in runs], axis=0)
        assert np.isfinite(p).all() and p.min() >= 0 and not (p * ~z["valid"][use, None]).any()
        for part, tag in [(p[:, :4], "p"), (p[:, 4:], "hit")]:
            if tag == "hit" and key == "direct":
                continue
            assert part.sum((1, 2)).max() < 1.00001
            result[tag + str(step)] = part
    np.savez(path(s, key), **result)
    print(
        s, key, round(time.monotonic() - start, 2), "s", torch.cuda.max_memory_allocated() // 2**20, "MiB", flush=True
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--model", choices=MAIN + TEST)
    parser.add_argument("--reply", action="store_true")
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), torch.__version__, flush=True)
    z, b = extra(*(inputs() if args.reply else data()))
    base, tests = (AGAIN, MORE) if args.reply else (MAIN, TEST)
    for s in [args.split] if args.split else SPLITS:
        for key in [args.model] if args.model else base + (tests if s == "strict" else ()):
            if args.reply:
                assert key in AGAIN + MORE
            train(z, b, s, key, args.reply)
