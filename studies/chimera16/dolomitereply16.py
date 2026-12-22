"""Dolomite. Trade or repeat after a friendly death.

Train and test on friendly side only. No-screen risk set. Primary
strict summed Brier for the first encounter with the killer over
the next 3.5 seconds including name, timing, outcome and trade,
comparing fan with no anchor features. Place retains relative
distance and orientation but drops map support. Project uses the
wall probes without agreement. Quarter rotates the probes while
retaining player poses. Wrong and Prior change anonymous reports
in the personal inputs only. Motion omits all reports. Economy
logits in the auxiliary loss are frozen from training-only clocks.
"""

import time

import numpy as np
import torch
from dolomiteanchor16 import OUT, load
from dolomitenet16 import SEEDS, SPLITS, Race, dense, fit, tensor
from dolomitenet16 import features as common

MAIN = ("fan", "none", "place", "project", "direct", "quarter")
TEST = ("wrong", "motion", "prior", "team", "backward", "shuffle", "solo", "parallel", "frozen")


def path(s, key):
    return OUT / f"dolomitereply-{s}-{key}-local.npz"


def features(z, key):
    prefix = "turn" if key == "quarter" else "front"
    a = z["anchor"] * (key != "none")
    b = z[prefix] * (key not in ("none", "place"))
    c = z[prefix + "_match"] * (key not in ("none", "place", "project", "motion"))
    extra = np.c_[a, b, c]
    if key == "shuffle":
        extra = extra[z["peer"]]
    return np.concatenate([common(z, key), dense(z, extra)], axis=2)


def run(models=MAIN, tests=TEST, model=Race, dest=path, build=features):
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = load()
    i = z["use"]
    code = z["code"]
    live = dense(z, np.ones(len(z["g"]), bool))
    y = tensor(z["win"].astype("f"))
    for s, choices in [(s, models) for s in SPLITS] + [("strict", tests)]:
        split = z["train_" + s] & i, z["test_" + s] & i
        for key in choices:
            now = time.monotonic()
            x = tensor(build(z, key))
            pred = (
                torch.stack(
                    [
                        fit(x, tensor(live), y, tensor(code), split, key, seed, tensor(z["offset_" + s]), model)
                        for seed in SEEDS
                    ]
                )
                .mean(0)
                .cpu()
                .numpy()
            )
            assert np.isfinite(pred).all() and pred.min() >= 0 and pred.max() <= 1
            np.testing.assert_allclose(pred[:, :91].sum(1), 1.0, atol=2.0e-6)
            assert not pred[:, :90].reshape(-1, 5, 18)[~live[i]].any()
            np.savez(dest(s, key), r=z["r"][i], tick=z["tick"][i], side=z["side"][i], pred=pred)
            print(s, key, round(time.monotonic() - now, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    run()
