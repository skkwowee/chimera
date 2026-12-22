"""Onyx. Forecast sampled view, fire time and reply from tick +38.

Factorize three screen outcomes by +64, four discharge windows and
seven first-hit and surviving trade outcomes by +128. Events overlap.
Score temporal order separately using the late first discharge bins.
Direct fits final classes and win. Independent shares the body.
"""

import time

import numpy as np
import torch
from labradoritecue16 import sine, wrap
from malachitechain16 import SEEDS, SPLITS, fit, tensor
from malachitechain16 import features as original
from onyxbank16 import OUT, load

MAIN = ("align", "blind", "stale", "peer", "direct", "independent")
TEST = (
    "flip",
    "sign",
    "frozen",
    "motion",
    "nostep",
    "still",
    "nohist",
    "unsigned",
    "winner",
    "early",
    "velocity",
    "end",
)


def path(s, k):
    return OUT / f"onyxgear-{s}-{k}-local.npz"


def features(z, key):
    base = original(z, key if key in ("motion", "nostep", "nohist") else "unsigned")
    base = base[:, : -z["direction"].shape[1]]
    p = z["pos"]
    t = np.array([0, 8, 16, 24, 32, 38])
    u = np.minimum(t, 0 if key == "frozen" else 16 if key == "early" else 38)
    yaw = p[:, 40 + u, 2]
    delta = wrap(yaw - yaw[:, :1])
    if key == "still":
        delta = delta * 0
    rate = wrap(np.diff(yaw, axis=1)) / np.diff(t)
    if key in ("still", "end"):
        rate = rate * 0
    step = p[:, 40 + u, 0:2] - p[:, 40:41, 0:2]
    dx, dy = step.transpose(2, 0, 1)
    lateral = (dy * sine(90 + yaw[:, :1]) - dx * sine(yaw[:, :1])) / 100
    ahead = (dx * sine(90 + yaw[:, :1]) + dy * sine(yaw[:, :1])) / 100
    dist = np.hypot(dx, dy) / 100
    own = np.c_[
        p[:, 40 + u[-1], 3] / 100,
        dist[:, 1:],
        lateral[:, 1:],
        ahead[:, 1:],
        rate,
        abs(rate),
        sine(delta[:, 1:]),
        abs(delta[:, 1:]) / 90,
    ]

    def track(cue, change):
        r = wrap(cue[:, None] - change)
        error = abs(r)
        prox = np.exp(-error / 22)
        close = prox[:, -1]
        return np.c_[
            np.sign(cue),
            sine(cue),
            sine(r),
            error / 90,
            prox,
            close * dist[:, -1],
            close * (abs(change[:, -1]) >= 25),
            np.sign(cue) * change[:, -1] / 90,
            (abs(cue) - error[:, -1]) / 90,
            close - prox[:, 2],
            error[:, -1] < 30,
        ]

    a = z["sign"]
    if key == "peer":
        a = z["peer"]
    if key == "flip":
        a = a * z["mirror"]
    view = delta.copy()
    if key == "stale":
        view[:, 3:] = view[:, 2:3]
    if key == "velocity":
        view[:, -1] += np.clip(rate[:, -1] * 6, -35, 35)
    if key == "end":
        view[:, 1:-1] = 0
    evidence = track(a, view)
    if key in ("blind", "motion", "unsigned"):
        evidence[:] = 0
    if key == "sign":
        evidence[:, 2:] = 0
    ally = track(z["rel"], delta)
    if key == "unsigned":
        ally[:] = 0
    return np.c_[base, own, ally, evidence].astype("f")


def labels(z):
    a = (z["view"] <= 64) * 1 + (z["late"] <= 64)
    b = (z["shot"] <= 128) * (1 + (z["shot"] > 64) + (z["shot"] > 96))
    hit = z["hit"] <= 128
    late = hit & (z["hit"] > 64)
    end = hit * 1 + late * 3 + z["clean"] + z["trade"]
    assert np.all(~z["trade"] | z["clean"])
    return np.c_[a, b, end, z["win"]].astype("int64")


def run():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = load()
    y = tensor(labels(z))
    for s, choices in [(s, MAIN) for s in SPLITS] + [("strict", TEST)]:
        split = z["train_" + s], z["test_" + s]
        for key in choices:
            start = time.monotonic()
            x = tensor(features(z, key))
            p = torch.stack([fit(x, y, split, key, seed) for seed in SEEDS]).mean(0).cpu().numpy()
            assert np.isfinite(p).all()
            np.testing.assert_allclose(p[:, :84].sum(1), 1.0, atol=2.0e-6)
            np.savez(path(s, key), r=z["r"], tick=z["tick"], j=z["j"], pred=p)
            print(s, key, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    run()
