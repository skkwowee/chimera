"""Epidote. Train next-kill paths conditional on the opposing purchase class.

Only the training partition uses observed equipment to learn each
conditional forecast. At inference enumerate *all* three hypotheses
for every pause. The private forecast files have a three-row axis
in fixed low, middle and high order. Weight them only by the public
estimate from epidotebank16. Masks keep the observed-label block
out of every evaluation pass. The dummy rows have no targets. All
normalization statistics, losses and updates use training rows only.
Blind zeros the purchase class. Feed gives a matched blind model
the same prior rounds and public weapon information as the buy model.
Primary is strict held joint Brier of Conditional against Blind.
"""

import time

import numpy as np
import torch
from dolomitenet16 import SEEDS, SPLITS, dense, fit, tensor
from dolomitenet16 import features as common
from dolomitevalue16 import target
from epidotebank16 import OUT, load

MAIN = ("conditional", "blind", "ledger", "feed", "motion", "winner", "parallel")
TEST = ("direct", "wrong", "team", "backward", "timing", "prior", "step", "gun", "solo", "frozen")


def path(s, k):
    return OUT / f"epidotenet-{s}-{k}-local.npz"


def features(z, key):
    x = common(z, key)
    cards = np.broadcast_to(z["public"][:, None, :], (*x.shape[:2], z["public"].shape[1]))
    return np.concatenate([x, cards * (key == "feed")], 2)


def expand(z, i, build, key, q):
    x = build(z, key)[i]
    modes = [q[i]] + [np.broadcast_to(a, (len(i), 3)) for a in np.eye(3, dtype="f")]
    buy = np.broadcast_to(np.concatenate(modes)[:, None, :], (4 * len(i), 5, 3))
    return tensor(np.concatenate([np.tile(x, (4, 1, 1)), buy * (key not in ("blind", "feed"))], 2))


def run(second=False, models=MAIN, tests=TEST, build=features, dest=path, source=load):
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = source(second)
    i = np.flatnonzero(z["use"]) if second else np.arange(len(z["r"]))
    q = target(z)

    def pad(k):
        return tensor(np.pad(z[k][i], (0, 3 * len(i))))

    code = pad("code")
    y = pad("win").float()
    mask = dense(z, np.ones(len(z["g"]), bool))[i]
    live = tensor(np.tile(mask, (4, 1)))
    for s, choices in [(s, models) for s in SPLITS] + [("strict", tests)]:
        tr = z["train_" + s][:, i]
        te = z["test_" + s][:, i]
        assert not (tr & te).any() and (te.sum(0) == 1).all()
        split = (np.pad(tr, ((0, 0), (0, 3 * len(i)))), np.tile(te, (1, 3)))
        split = (split[0], np.pad(split[1], ((0, 0), (len(i), 0))))
        offset = tensor(np.tile(z["offset_" + s][:, i], (1, 4)))
        for key in choices:
            now = time.monotonic()
            x = expand(z, i, build, key, q)
            pred = (
                torch.stack([fit(x, live, y, code, split, key, seed, offset) for seed in SEEDS])
                .mean(0)
                .cpu()
                .numpy()
                .reshape(3, len(i), 92)
                .transpose(1, 0, 2)
            )
            assert np.isfinite(pred).all() and pred.min() >= 0 and pred.max() <= 1
            np.testing.assert_allclose(pred[:, :, :91].sum(2), 1, atol=2e-6)
            assert not pred[:, :, :90].reshape(len(i), 3, 5, 18).transpose(0, 2, 1, 3)[~mask].any()
            if key in ("blind", "feed"):
                np.testing.assert_allclose(pred[:, 0], pred[:, 2], atol=2e-6)
            np.savez(dest(s, key), r=z["r"][i], tick=z["tick"][i], side=z["side"][i], pred=pred)
            print(s, key, round(time.monotonic() - now, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    run()
