"""Nephrite. Is converging pressure visible before a second casualty?

Spectator only. At +32 use all ten live actor states. For each
opposing pair summarize a covered line, reciprocal aim, other allies
on target, angular diversity of those allies and conditional risk
when the target returns attention. Pool per actor in both directions.
Keep the original Malachite graph for every matched comparison.
"""

import time

import numpy as np
import torch
from ilmeniteten16 import indices
from malachitenet16 import OUT, SEEDS, SPLITS, at, fit, load, targets, tensor
from malachitenet16 import features as prior

MAIN = ("pressure", "padded", "solo", "wallonly", "rotate")
TEST = (
    "earlier",
    "impact",
    "misplaced",
    "wrong",
    "silent",
    "motion",
    "nosmoke",
    "meanonly",
    "narrow",
    "broad",
    "noaux",
    "free",
)


def path(s, k):
    return OUT / f"nephritenet-{s}-{k}-local.npz"


def pressure(z, k):
    src = at(z, 16 if k == "earlier" else 0 if k == "impact" else 32)
    pose = src["ten_x"][:, -1]
    pos = pose[:, :, :3]
    live = z["ten_live"]
    sight = src["ten_view"]
    wall = src["ten_wall"]
    if k == "wallonly":
        sight = wall
    if k == "nosmoke":
        sight = src["ten_plain"]
    i = np.arange(10)
    valid = live[:, :, None] & live[:, None, :] & (i[:, None] // 5 != i[None, :] // 5)
    # i aims at j. A second ally a can pressure j as well.
    ready = np.where(valid, sight[:, :, :, 2], 0)
    if k == "narrow":
        ready = ready**2
    if k == "broad":
        ready = ready**0.5
    face = ready.transpose(0, 2, 1)
    possible = valid * sight[:, :, :, 0]
    target = valid * wall[:, :, :, 0]
    total = ready.sum(1, keepdims=True)
    extra = (total - ready).clip(0)
    seen = (possible.sum(1, keepdims=True) - possible).clip(0)
    open_line = target.sum(1, keepdims=True) - target
    delta = pos[:, :, None] - pos[:, None]
    unit = delta / np.linalg.norm(delta, axis=-1, keepdims=True).clip(1)
    resultant = (ready[:, :, :, None] * unit).sum(1, keepdims=True)
    spread = (total - (unit * resultant).sum(3)).clip(0)
    # Count outgoing attention toward others from j, never same-side pairs.
    distract = (face.sum(1, keepdims=True) - face).clip(0)
    if k == "solo":
        spread *= 0
        extra *= 0
        seen *= 0
        open_line *= 0
        distract *= 0
    hp = pose[:, :, 5] / 100
    cost = pose[:, :, 7] / 4000
    danger = ready * (1 - face)
    shared = ready * extra
    recent = src["ten_events"][:, :, 0, :2].sum(2) > 0
    v = np.stack(
        [
            ready,
            possible,
            target,
            ready * face,
            danger,
            face * (1 - ready),
            ready * seen,
            ready * open_line,
            shared,
            ready * spread,
            possible * spread,
            face * spread,
            face * extra,
            ready * distract,
            possible * distract,
            possible * extra,
            ready * recent[:, :, None],
            ready * recent[:, None, :],
            ready * hp[:, None, :],
            ready * cost[:, None, :],
            face * hp[:, :, None],
            face * cost[:, :, None],
            ready * (1 - sight[:, :, :, 4]),
            ready * (1 - sight[:, :, :, 5]),
            target * face * seen,
        ],
        3,
    )
    p = np.concatenate([v.sum(1), v.sum(2), v.max(1), v.max(2)], 2)
    if k == "rotate":
        p = p[np.arange(len(p))[:, None], indices(live)]
    if k == "meanonly":
        team = p.reshape(len(p), 2, 5, -1)
        p = np.broadcast_to(team.sum(2, keepdims=True) / 5, team.shape).reshape(p.shape)
    return p * (k != "padded")


def features(z, k):
    x, g = prior(z, k)
    return np.concatenate([x, pressure(z, k)], 2).astype("f"), g


def run():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = load()
    args = (
        tensor(z["ten_live"]),
        tensor(np.arange(10)[None, :] // 5 == z["side"][:, None]),
        tensor(z["ten_y"].astype("f")),
        tensor(z["win"].astype("f")),
    )
    for s, choices in [(s, MAIN) for s in SPLITS] + [("strict", TEST)]:
        split = z["train_" + s], z["test_" + s]
        for key in choices:
            start = time.monotonic()
            x, g = features(z, key)
            inputs = tensor(x), tensor(g)
            p = torch.stack([fit(*inputs, *args, tensor(targets(z)), split, key, seed) for seed in SEEDS]).cpu().numpy()
            assert np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1
            np.testing.assert_allclose(p[:, :, :11].sum(2), 1.0, atol=2.0e-6)
            assert not p[:, :, :10][:, ~z["ten_live"]].any()
            np.savez(path(s, key), r=z["r"], tick=z["tick"], v=z["v"], pred=p)
            print(s, key, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    run()
