"""Kyanite. Can view sectors identify who will return damage?

Pool injury, +16, +32. Predict first responder, shot timing,
trade and survival using Ilmenite name-first training. Preserve
the last 34 cue columns for the separate audio and screen encoder.
Append current and past visual sectors, friendly movement and the
overlap of recent reports and views. Only play-side estimates. No
hidden opponent, future labels or identity tracking in features.
Compare against the same padded architecture without additions.
"""

import time

import numpy as np
import torch
from ilmenitenet16 import SEEDS, SPLITS, encode, fit, tensor
from ilmenitenet16 import features as original
from kyanitebank16 import OUT, load

MAIN = ("strips", "baseline", "look", "drift", "deaf", "direct")
TEST = (
    "wrong",
    "old",
    "mirror",
    "team",
    "silent",
    "gun",
    "step",
    "nomove",
    "rotate",
    "shuffle",
    "single",
    "solo_view",
    "victim",
    "flat",
)


def path(s, k):
    return OUT / f"kyanitestrip-{s}-{k}-local.npz"


def features(z, key):
    x = original(z, key)
    j = np.arange(len(x))
    victim = z["v"] % 5
    strips = z["strips"].copy()
    if key == "mirror":
        strips[:, :, :, :5] = strips[:, :, :, 4::-1].copy()
    if key == "flat":
        strips[:, :, :, :5] = strips[:, :, :, :5].any(-1, keepdims=True)
    if key == "old":
        strips = np.repeat(strips[:, :, :2], 2, 2)
        x[:, :, -18] = strips[:, :, -1].any(-1)
        x[:, :, -1] = x[j, victim, -18, None]
    if key in ("deaf", "baseline", "drift"):
        strips[:] = False
    if key == "look":
        strips[:, :, :-1] = False
    motion = z["drift"] * (key not in ("nomove", "baseline", "look"))
    seen = strips.any(3)
    active = seen[:, :, 1:] & ~seen[:, :, :-1]
    change = seen[:, :, :-1] & ~seen[:, :, 1:]
    link = np.concatenate([active, change, (active * motion[:, :, :, 0]), (seen[:, :, 1:] * motion[:, :, :, 2])], 2)
    if key == "look":
        link[:] = 0
    view = np.concatenate([strips.reshape(len(j), 5, -1), link], 2)
    movement = motion.reshape(len(j), 5, -1)
    parent = np.concatenate([view[j, victim] * (key != "solo_view"), movement[j, victim]], 1)
    if key == "victim":
        view[:] = 0
    if key in ("wrong", "shuffle"):
        view = view[j[:, None], z["peer"]]
        if key == "shuffle":
            x[:, :, -18] = x[j[:, None], z["peer"], -18]
    if key == "team":
        keep = z["live"][:, :, None]
        view = np.broadcast_to(np.where(keep, view, 0).max(1, keepdims=True), view.shape)
        x[:, :, -18] = (x[:, :, -18] * z["live"]).max(1, keepdims=True)
    return np.concatenate(
        [
            x[:, :, :-34],
            view,
            movement,
            np.broadcast_to(parent[:, None], (*view.shape[:2], parent.shape[1])),
            x[:, :, -34:],
        ],
        2,
    ).astype("f")


def run():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = load()
    quiet = z["live"] & (z["flags"][:, :, 1] == 0)
    for s, choices in [(s, MAIN) for s in SPLITS] + [("strict", TEST)]:
        for key in choices:
            start = time.monotonic()
            split = (z["train_" + s] & ((z["age"] == 16) | (key != "single")), z["test_" + s])
            assert not (split[0] & split[1]).any()
            args = (
                tensor(features(z, key)),
                tensor(z["live"]),
                tensor(quiet),
                tensor(z["win"].astype("f")),
                tensor(encode(z)),
            )
            p = (
                torch.stack([fit(*args, split, "direct" if key == "direct" else "owner", seed) for seed in SEEDS])
                .mean(0)
                .cpu()
                .numpy()
            )
            assert np.isfinite(p).all()
            np.testing.assert_allclose(p[:, :91].sum(1), 1, atol=2e-6)
            q = p[:, :90].reshape(-1, 5, 3, 6)
            assert not q[~z["live"]].any() and not q[:, :, 1:][~quiet].any()
            np.savez(path(s, key), r=z["r"], tick=z["tick"], v=z["v"], age=z["age"], pred=p)
            print(s, key, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    run()
