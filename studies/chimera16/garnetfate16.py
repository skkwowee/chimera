"""Garnet. Value the predicted survival of both duelists and the rest.

Predict victim survival, attacker survival or teammate finish, then
the net sign of other deaths. Integrate these 18 paths over three
possible opposing purchase tiers. Only training examples have the
realized bucket. Evaluate at +16 using the same clock for fitting.
Compare strict Brier against Beyond's logistic path forecast.
"""

import time

import numpy as np
import torch
from dolomitenet16 import SEEDS, SPLITS, fit, tensor
from garnetalert16 import OUT, features, load
from torch import nn
from torch.nn import functional as F

MAIN = ("tree", "flat", "deaf", "silent", "winner")
TEST = ("wrong", "prior", "team", "older", "solo", "step")


def path(s, k):
    return OUT / f"garnetfate-{s}-{k}-local.npz"


def data():
    raw = load()
    at = raw["age"] == 16
    z = {k: (v[:, at] if k.startswith(("train_", "test_")) else v[at]) for k, v in raw.items()}
    with np.load(OUT / "garnetcost-local.npz") as f:
        for k in ("r", "tick", "v", "age"):
            np.testing.assert_array_equal(z[k], f[k])
        z.update(dict(f))
    return z


class Tree(nn.Module):
    def __init__(self, n, width, key):
        super().__init__()

        def w(a, b, k=1):
            return nn.Parameter(torch.randn(n, a, b, device="cuda") * k / a**0.5)

        self.key = key
        self.start = w(width, 40)
        self.team = w(80, 32)
        self.out = w(32, 26, 0.25)
        self.bias = nn.Parameter(torch.zeros(n, 1, 26, device="cuda"))
        self.win = w(32, 1, 0.25)
        self.prior = tensor(np.log(np.array([0.08, 0.84, 0.08], "f")))

    def forward(self, x, live):
        n, m = x.shape[:2]
        f = F.silu(x.flatten(1, 2) @ self.start).view(n, m, 5, 40)
        mean = (f * live[..., None]).sum(2) / live.sum(2, keepdim=True).clamp_min(1)
        peak = f.masked_fill(~live[..., None], -1.0e4).amax(2)
        h = F.silu(torch.cat([mean, peak * (self.key != "solo")], -1) @ self.team)
        v = h @ self.out + 4 * self.bias
        win = (h @ self.win).squeeze(-1)
        victim = v[..., :2]
        actor = v[..., 2:8].view(n, m, 2, 3)
        others = v[..., 8:].view(n, m, 2, 3, 3) + self.prior
        if self.key == "flat":
            joint = victim[..., None, None] + actor[..., None] + others
            return joint.flatten(2).log_softmax(-1), win
        joint = victim.log_softmax(-1)[..., None, None] + actor.log_softmax(-1)[..., None] + others.log_softmax(-1)
        return joint.flatten(2), win


def run():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = data()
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
            pred = torch.stack([fit(x, live, y, code, split, key, seed, offset, Tree) for seed in SEEDS]).mean(0)
            p = pred.cpu().numpy().reshape(3, n, 19).transpose(1, 0, 2)
            assert np.isfinite(p).all()
            np.testing.assert_allclose(p[:, :, :18].sum(2), 1, atol=2e-6)
            np.savez(path(s, key), r=z["r"][i], tick=z["tick"][i], v=z["v"][i], pred=p)
            print(s, key, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    run()
