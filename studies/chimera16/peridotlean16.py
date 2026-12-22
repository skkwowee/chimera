"""Peridot. Which redundant inputs impair the ten-slot hazard estimates?

Keep the actor inputs at the same padded width as the dense models.
At +32 retain a short pose change, summarize steps, shots and injury,
keep personal sight and wall maxima plus immediate ranges and aim.
Control dropout per actor and share the unchanged graph and auxiliary
tasks. Exploratory follow-up to the compact model. Spectator only.
"""

import time

import numpy as np
import torch
from peridotnet16 import OUT, SEEDS, SPLITS, fit, fraction, indices, load, targets, tensor
from peridotnet16 import features as base

MAIN = ("lean", "full", "actor", "physical", "direct")
TEST = (
    "free",
    "silent",
    "wrong",
    "delay",
    "motion",
    "misplaced",
    "noevent",
    "noinventory",
    "thin",
    "bodyonly",
    "historyonly",
    "light",
    "heavy",
    "fullwide",
    "snap",
)


def path(s, k):
    return OUT / f"peridotlean-{s}-{k}-local.npz"


def features(z, k):
    x, g = base(z, "compact")
    if k == "fullwide":
        return x, g
    for start in range(82, 242, 40):
        # Five range and crosshair summaries, then 15 sight channels.
        keep = [0, 1, 5, 6, 7, 9, 10, 11, 12, 14, 17, 19]
        if k == "snap":
            keep = [0, 1, 5, 6, 7]
        if k == "thin":
            keep = [1, 5, 7, 9]
        x[:, :, start + np.setdiff1d(np.arange(20), keep)] = 0
    x[:, :, 24:42] = 0
    if k == "motion":
        x[:, :, 15:42] = 0
    if k == "physical":
        x[:, :, 162:242] = 0
    if k == "misplaced":
        x[:, :, 162:242] = x[np.arange(len(x))[:, None], indices(z["ten_live"]), 162:242]
    if k == "delay":
        x[:, :, 66:82] = base(z, "start")[0][:, :, 66:82]
    if k == "silent":
        x[:, :, 66:82] = 0
    if k == "wrong":
        x[:, :, 66:82] = x[np.arange(len(x))[:, None], indices(z["ten_live"]), 66:82]
    if k == "noevent":
        x[:, :, 42:66] = 0
    if k == "noinventory":
        x[:, :, -17:] = 0
    return x, g


def run():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = load()
    args = (
        tensor(z["ten_live"]),
        tensor(np.arange(10)[None, :] // 5 == z["side"][:, None]),
        tensor(np.concatenate([z["ten_y"], fraction(z)[:, :, None]], 2).astype("f")),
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
