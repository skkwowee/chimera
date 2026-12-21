"""Refit the first contest with alternate paths and local headings.

Keep Shoal's input width identical, replacing its two spare 12-column
response blocks by approach to an opponent using the first navigation
successors toward that opponent. Keep the original coarse paths in
every model. Nav uses the smoothed multi-node route, air substitutes
an unobstructed straight line, stale shifts the new measurements back
one second, other assigns the new movement to a different living ally.
Still removes motion channels, blind removes facing and successor
alignment, direct drops the damage, trade and survival supervision.

For focus, keep the basic new navigation measurements and replace
four interactions with approach and change in aim after a possible
cue in the previous half-second. A cue is an estimated step, shot,
screen opportunity or HP link. Prior lags just those cue measurements
and rotate replaces only those cues with another teammate's. None imply
perception. The opponent assignment is spectator information only.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import argparse
import time

import numpy as np
import torch
from estuarynet16 import SEEDS
from gapfresh16 import rotate
from history16 import OUT, development
from islegrid16 import I, J
from northnet16 import prepare
from shoalgrid16 import REV, unit
from shoalnet16 import SPLITS, STEPS, one
from shoalnet16 import data as source
from shoalnet16 import design as baseline

MAIN = ("nav", "air", "focus")
TEST = ("stale", "other", "still", "blind", "direct", "prior", "rotate")


def path(split, key):
    return OUT / f"tarnwave-{split}-{key}-local.npz"


def data():
    z, b = source()
    with np.load(OUT / "tarnroute-local.npz") as f:
        for k in ("r", "valid"):
            np.testing.assert_array_equal(z[k], f[k])
        b["nav"] = f["x"]
        b["stale"] = f["lag"]
    x = development()[1][z["r"], -3:]
    live = x[:, -1, :, 5] > 0
    np.testing.assert_array_equal(live[:, I] & live[:, J], z["valid"])
    pos = x[:, :, :, :3]
    ray = pos[:, :, J] - pos[:, :, I]
    dist = np.linalg.norm(ray, axis=3)
    delta = np.diff(pos[:, :, I, :2], axis=1)
    dot = (delta * unit(ray[:, :-1, :, :2])).sum(3) / 125
    rate = dot[:, 1]
    close = rate + rate[:, REV]
    facing = np.deg2rad(x[:, -1, I, 3])
    aim = (np.stack([np.cos(facing), np.sin(facing)], 2) * unit(ray[:, 2, :, :2])).sum(2)
    near = np.exp(-dist[:, 2] / 700)
    advance = (dist[:, 0] - dist[:, 2]) / 250
    step = (dist[:, 1] - dist[:, 2]) / 125
    b["air"] = (
        np.stack(
            [
                near,
                near * 0,
                near * 0,
                aim,
                rate,
                close,
                advance,
                step,
                near * rate,
                near * close,
                near * aim,
                near * advance,
            ],
            2,
        ).astype("f")
        * z["valid"][:, :, None]
    )
    peer = rotate(live)
    b["order"] = peer[:, I] * 5 + J % 5
    np.testing.assert_allclose(near * z["valid"], b["air"][:, :, 0], atol=1e-6)
    assert (b["nav"][:, :, 0] <= b["air"][:, :, 0] + 1e-5).all()
    return z, b


def design(z, b, key):
    v = baseline(z, b, "team")
    now = b[key if key in ("air", "stale") else "nav"].copy()
    if key == "other":
        moved = b["nav"][np.arange(len(now))[:, None], b["order"]]
        ix = [3, 4, 5, 6, 7, 8, 9, 10, 11]
        now[:, :, ix] = moved[:, :, ix]
        now *= z["valid"][:, :, None]
    if key == "still":
        now[:, :, [4, 5, 6, 7, 8, 9, 11]] = 0
    if key == "blind":
        now[:, :, [2, 3, 10]] = 0
    if key in ("focus", "prior", "rotate"):
        response = b[{"prior": "prior", "rotate": "swap"}.get(key, "react")]
        cue = response[:, :, :4].any(2)
        now[:, :, 8:] = np.stack(
            [now[:, :, 4] * cue, now[:, :, 3] * cue, response[:, :, 10], now[:, :, 0] * response[:, :, 8]], 2
        )
    # Each directed side uses 10 formation, 8 potential support,
    # 12 new channels. The first 12 are Shoal's raw paths.
    u = v["action"]
    assert u.shape[2] == 72 and not u[:, :, 30:42].any() and not u[:, :, 60:].any()
    u[:, :, 30:42] = now
    u[:, :, 60:] = now[:, REV]
    assert not u[~z["valid"]].any() and np.isfinite(u).all()
    return v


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
