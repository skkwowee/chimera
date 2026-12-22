"""Labradorite. Which teammate is already engaging after a wound?

Use four friendly gun, step and hit bins, paired with possible
anonymous center-screen contact and estimated sounds. Compare the
same architecture with no new inputs, personal activity alone,
earlier input, misplaced and pooled cue assignments. Aim estimates
are coarse, and simultaneous events do not establish perception.
"""

import time

import numpy as np
import torch
from ilmenitenet16 import SEEDS, SPLITS, encode, fit, tensor
from kyanitestrip16 import features as strips
from labradoritebank16 import OUT, load

MAIN = ("burst", "baseline", "pulse", "strips", "deaf", "direct")
TEST = (
    "silent",
    "gun",
    "step",
    "wrong",
    "misplaced",
    "team",
    "prior",
    "reverse",
    "rotate",
    "static",
    "single",
    "drift",
    "nohit",
    "quiet",
    "old",
    "stale",
)


def path(s, k):
    return OUT / f"labradoriteburst-{s}-{k}-local.npz"


def features(z, key):
    control = dict(
        pulse="baseline", burst="strips", misplaced="shuffle", static="nomove", stale="older", wrong="wrong"
    ).get(key, key)
    x = strips(z, control)
    shots = z["pulses"].copy()
    if key == "prior":
        shots = np.repeat(shots[:, :, :, 2:], 2, 3)
    if key == "reverse":
        shots = shots[:, :, :, ::-1]
    if key == "nohit":
        shots[:, :, 2] = 0
    if key == "quiet":
        shots[:, :, 0] = 0
    if key == "rotate":
        shots = shots[np.arange(len(x))[:, None], z["peer"]]
    if key in ("strips", "baseline"):
        shots[:] = 0
    frame = z["strips"][:, :, ::-1].copy()
    if key in ("deaf", "pulse", "strips", "baseline", "drift"):
        frame[:] = 0
    if key == "old":
        frame = np.repeat(frame[:, :, 2:], 2, 2)
    sound = z["notes"].copy()
    if key in ("deaf", "silent", "pulse", "strips", "baseline"):
        sound[:] = 0
    if key == "stale":
        sound = np.repeat(sound[:, :, :, 2:], 2, 3)
    if key == "step":
        sound[:, :, 1] = 0
    if key == "gun":
        sound[:, :, 0] = 0
    if key in ("misplaced", "wrong"):
        frame = frame[np.arange(len(x))[:, None], z["peer"]]
    if key == "wrong":
        sound = sound[np.arange(len(x))[:, None], z["peer"]]
    if key == "team":
        frame = np.broadcast_to((frame & z["live"][:, :, None, None]).any(1, keepdims=True), frame.shape)
        sound = np.broadcast_to((sound & z["live"][:, :, None, None, None]).any(1, keepdims=True), sound.shape)
    gun, step, hurt = shots.transpose(2, 0, 1, 3) > 0
    center = frame[:, :, :, 2]
    see = frame.any(3)
    hear = sound.any((2, 4))
    joint = np.concatenate([gun & center, gun & see, step & see, hurt & see, gun & hear, step & hear], 2)
    u = np.concatenate([shots.reshape(len(x), 5, -1), joint], 2)
    injured = shots[np.arange(len(x)), z["v"] % 5].reshape(len(x), 1, -1)
    return np.concatenate([x[:, :, :-34], u, np.broadcast_to(injured, (*u.shape[:2], 12)), x[:, :, -34:]], 2).astype(
        "f"
    )


def run():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = load()
    quiet = z["live"] & (z["flags"][:, :, 1] == 0)
    for s, choices in [(s, MAIN) for s in SPLITS] + [("strict", TEST)]:
        for key in choices:
            start = time.monotonic()
            split = (z["train_" + s] & ((z["age"] == 32) | (key != "single")), z["test_" + s])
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
