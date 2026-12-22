"""Jasper. Separate physical lines from possible perception.

Spectator only. Compare concurrent wall and screen histories to
either source padded to the same width. All models keep actor pose,
aim, prior activity and the same wall-based message edges except the
screen-only and edge controls. Cycle incoming and outgoing screen
summaries across live teammates as a control for personal alignment.
Use the same first-loss likelihood as Linked.
"""

import time

import numpy as np
import torch
from ilmeniteten16 import indices
from jaspernet16 import OUT, SEEDS, SPLITS, fit, load, targets, tensor
from jaspernet16 import features as base

MAIN = ("both", "screen", "physical", "clear")
TEST = ("misplaced", "edge", "older", "incoming", "outgoing", "silent", "wrong")


def path(s, k):
    return OUT / f"jaspergate-{s}-{k}-local.npz"


def features(z, key):
    wall, edges = base(z, "wall")
    view, oriented = base(z, "plain" if key == "clear" else key)
    if key in ("screen", "edge"):
        edges = oriented
    if key == "wrong" or key == "silent":
        wall[:, :, :-80] = view[:, :, :-80]
    if key == "screen":
        wall[:, :, -80:] = 0
    extra = view[:, :, -80:].copy()
    if key == "physical":
        extra[:] = 0
    if key == "incoming":
        extra[:, :, :40] = 0
    if key == "outgoing":
        extra[:, :, 40:] = 0
    if key == "misplaced":
        extra = extra[np.arange(len(view))[:, None], indices(z["ten_live"])]
    if key == "older":
        # Retain current pose and wall features. Replace recent
        # view blocks with the impact-time visibility and aim only.
        v = z["ten_view"][:, :, :, [4, 5]]
        extra[:] = 0
        extra[:, :, :4] = np.concatenate([v.max(2), v.sum(2)], 2)
        extra[:, :, 40:44] = np.concatenate([v.max(1), v.sum(1)], 2)
    return np.concatenate([wall, extra], 2), edges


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
