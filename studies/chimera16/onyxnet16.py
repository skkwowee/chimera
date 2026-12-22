"""Onyx. Cross shooter readiness with victim vulnerability at half a second.

Ten-slot spectator hazard study. All refits retain the Nephrite inputs except
explicit controls. Padded removes only the new block. Rotate gives each
live teammate the block of a different live teammate when possible.
"""

import time

import numpy as np
import torch
from nephritegear16 import OUT, SEEDS, SPLITS, at, fit, fraction, indices, load, targets, tensor
from nephritegear16 import features as previous

MAIN = ("duel", "padded", "rotate", "stale", "direct")
TEST = ("physical", "silent", "wrong", "motion", "misplaced", "noload", "nohpedge", "noaim", "alone")


def path(s, k):
    return OUT / f"onyxnet-{s}-{k}-local.npz"


def features(z, k):
    x, g = previous(z, k)
    h = 0 if k == "stale" else 32
    now = at(z, h)
    kit = z["kit" + str(h)]
    hp = now["ten_x"][:, -1, :, 5].clip(0, 100) / 100
    side = now["ten_wall" if k == "physical" else "ten_view"]
    view, near, aim = side[:, :, :, :3].transpose(3, 0, 1, 2)
    ready = kit[:, :, 16, None] if k != "noload" else np.ones_like(hp[:, :, None])
    harm = 1 - hp[:, None, :] if k != "nohpedge" else np.zeros_like(hp[:, None, :])
    if k == "noaim":
        aim = view
    line = aim * ready
    other = (line.sum(1, keepdims=True) - line).clip(0, 1) if k != "alone" else 0 * line
    reverse = line.transpose(0, 2, 1)
    pair = np.stack(
        [
            view * ready,
            near * ready,
            line,
            line * harm,
            view * ready * harm,
            line * kit[:, :, 4, None],
            line * kit[:, :, 6, None],
            line * (1 - reverse),
            line * other,
            view * other,
            line * (1 - ready.transpose(0, 2, 1)),
        ],
        3,
    )
    cross = np.concatenate([pair.max(2), pair.sum(2), pair.max(1), pair.sum(1)], 2)
    if k == "padded":
        cross[:] = 0
    if k == "rotate":
        cross = cross[np.arange(len(x))[:, None], indices(z["ten_live"])]
    return np.concatenate([x, cross], 2).astype("f"), g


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
