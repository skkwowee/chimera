"""Hematite. How much do changing views and reachable cover add?

Compare the same flat 18-outcome model and paired seeds with and
without changes in anonymous screens, damage rhythm and a weighted
summary of exposure to hypothetical lanes. Baseline pads new terms
with zeros. Deaf excludes screens and sound. Wrong cycles personal
sound, misplaced also cycles personal screens across living helpers.
Prior removes helper prehistory. No outcome enters the features.
"""

import time

import numpy as np
import torch
from garnetalert16 import features as core
from garnetfate16 import OUT, SEEDS, SPLITS, Tree, fit, tensor
from hematitebank16 import load

MAIN = ("cover", "baseline", "time", "deaf", "tree", "winner")
TEST = (
    "wrong",
    "prior",
    "team",
    "silent",
    "older",
    "no_history",
    "no_damage",
    "entry",
    "right",
    "ahead",
    "back",
    "misplaced",
)


def path(s, k):
    return OUT / f"hematitenet-{s}-{k}-local.npz"


class Flat(Tree):
    def __init__(self, n, width, key):
        super().__init__(n, width, "tree" if key == "tree" else "flat")


def features(z, key):
    j = np.arange(len(z["v"]))
    victim = z["v"] % 5
    base = core(z, "wrong" if key == "misplaced" else key)
    history = z["history"] * (key not in ("baseline", "deaf", "audio", "no_history"))
    damage = z["damage"] * (key not in ("baseline", "no_damage"))
    parent = history[j, victim]
    if key == "misplaced":
        base[:, :, -18] = base[j[:, None], z["peer"], -18]
        history = history[j[:, None], z["peer"]]
    w = (0.15 + 0.85 * z["profile"][:, :, 0]) * (0.05 + z["profile"][:, :, 1])
    w /= w.sum(1, keepdims=True)
    motion = key if key in ("entry", "right", "ahead", "back") else "pocket"
    geo = np.concatenate([np.einsum("ij,ijk->ik", w, z["cover_" + k]) for k in ("static", motion, "ally")], 1)
    shared = np.c_[parent, damage, geo * (key not in ("baseline", "time"))].astype("f")
    return np.concatenate(
        [base, history, np.broadcast_to(shared[:, None], (*base.shape[:2], shared.shape[1]))], 2
    ).astype("f")


def run():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = load()
    i = np.flatnonzero(z["age"] == 16)
    n = len(i)
    aug = np.r_[np.arange(len(z["r"])), np.tile(i, 3)]
    bucket = np.concatenate([z["bucket"], np.eye(3, dtype="f").repeat(n, axis=0)])
    live = tensor(z["live"][aug])
    code = tensor(np.pad(z["ending"], (0, 3 * n)))
    y = tensor(np.pad(z["win"].astype("f"), (0, 3 * n)))
    for s, choices in [(s, MAIN) for s in SPLITS] + [("strict", TEST)]:
        tr = z["train_" + s]
        te = z["test_" + s][:, i]
        assert not (tr[:, i] & te).any()
        split = (np.pad(tr, ((0, 0), (0, 3 * n))), np.pad(np.tile(te, (1, 3)), ((0, 0), (len(aug) - 3 * n, 0))))
        offset = tensor(np.zeros(split[0].shape, "f"))
        for key in choices:
            start = time.monotonic()
            role = features(z, key)[aug]
            context = np.c_[z["cost"][aug], bucket]
            x = tensor(
                np.concatenate([role, np.broadcast_to(context[:, None], (*role.shape[:2], context.shape[1]))], 2)
            )
            pred = torch.stack([fit(x, live, y, code, split, key, seed, offset, Flat) for seed in SEEDS]).mean(0)
            p = pred.cpu().numpy().reshape(3, n, 19).transpose(1, 0, 2)
            assert np.isfinite(p).all()
            np.testing.assert_allclose(p[:, :, :18].sum(2), 1, atol=2e-6)
            np.savez(path(s, key), r=z["r"][i], tick=z["tick"][i], v=z["v"][i], pred=p)
            print(s, key, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    run()
