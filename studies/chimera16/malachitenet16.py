"""Malachite. Does a half second of updated evidence change the forecast?

+32 spectator analysis, future two-second outcomes only. Each refit
uses the same eligible rows, including the stale controls. Hold back
only selected channels or the whole state. Body includes inventory,
movement and health. Space holds only enemy geometry and sight fixed.
The graph still uses current distances unless the entire pose is old.
"""

import time

import numpy as np
import torch
from jaspergate16 import features as gate
from jaspernet16 import SEEDS, SPLITS, fit, targets, tensor
from malachitebank16 import OUT, at, load

MAIN = ("now", "start", "mid", "sight", "history", "physical")
TEST = ("space", "body", "sound", "events", "silent", "wrong", "misplaced", "motion", "screen", "noaux", "free", "edge")


def path(s, k):
    return OUT / f"malachitenet-{s}-{k}-local.npz"


def features(z, k):
    now = at(z, 0 if k == "start" else 16 if k == "mid" else 32)
    old = at(z, 0)
    choices = {
        "sight": ["view"],
        "space": ["wall", "view", "plain", "space"],
        "body": ["x"],
        "history": ["sound", "events"],
        "sound": ["sound"],
        "events": ["events"],
    }
    for item in choices.get(k, []):
        now["ten_" + item] = old["ten_" + item]
    x, g = gate(now, k)
    if k == "motion":
        x[:, :, 15:42] = 0
    extra = np.broadcast_to(now["public"][:, None], (*x.shape[:2], 3))
    return np.concatenate([x, extra], 2).astype("f"), g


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
