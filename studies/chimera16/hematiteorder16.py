"""Hematite. Does teaching the order of deaths improve round forecasts?

Predict victim death clock, then attacker's clock given victim clock,
then teammate finish given both and the sign of other deaths given
the coarse path. Death bins are through .5, 1 and 2 seconds or none.
Integrate clocks and buy at test time. Fixed sham bins use seeded
independent noise instead of the true time of each observed death.
Collapse puts every death in the first bin. Same architecture, seeds
and outer folds. No deaths used as inputs.
"""

import time

import numpy as np
import torch
from hematitenet16 import OUT, SEEDS, SPLITS, features, fit, load, tensor
from torch import nn
from torch.nn import functional as F

MAIN = ("order", "sham", "collapse")
TEST = ("deaf", "baseline", "no_damage", "time")


def path(s, k):
    return OUT / f"hematiteorder-{s}-{k}-local.npz"


def labels(z, k):
    dead = z["deadlines"] < 999
    ix = np.searchsorted([32, 64], z["deadlines"]) + 1
    if k == "sham":
        ix = np.random.default_rng(519).integers(1, 4, ix.shape)
    if k == "collapse":
        ix = np.ones_like(ix)
    a, b = (ix * dead).T
    end = z["ending"]
    who = end // 3 % 3
    np.testing.assert_array_equal(a > 0, end >= 9)
    np.testing.assert_array_equal(b > 0, who > 0)
    return (a * 7 + 2 * b - (who == 1)) * 3 + end % 3


class Order(nn.Module):
    def __init__(self, n, width, key):
        super().__init__()

        def w(a, b, k=1):
            return nn.Parameter(torch.randn(n, a, b, device="cuda") * k / a**0.5)

        self.start = w(width, 40)
        self.team = w(80, 32)
        self.out = w(32, 50, 0.25)
        self.bias = nn.Parameter(torch.zeros(n, 1, 50, device="cuda"))
        self.win = w(32, 1, 0.25)
        self.prior = tensor(np.log(np.array([0.08, 0.84, 0.08], "f")))
        self.clock = tensor(np.log(np.array([0.52, 0.30, 0.1, 0.08], "f")))
        self.result = tensor(np.array([0, 1, 2, 1, 2, 1, 2]))
        self.v = tensor(np.array([0, 1, 1, 1]))

    def forward(self, x, live):
        n, m = x.shape[:2]
        f = F.silu(x.flatten(1, 2) @ self.start).view(n, m, 5, 40)
        mean = (f * live[..., None]).sum(2) / live.sum(2, keepdim=True).clamp_min(1)
        peak = f.masked_fill(~live[..., None], -1.0e4).amax(2)
        h = F.silu(torch.cat([mean, peak], -1) @ self.team)
        v = h @ self.out + 4 * self.bias
        win = (h @ self.win).squeeze(-1)
        victim = (v[..., :4] + self.clock).log_softmax(-1)
        actor = (v[..., 4:20].view(n, m, 4, 4) + self.clock).log_softmax(-1)
        help_logit = v[..., 20:32].view(n, m, 4, 3)
        helper = F.log_softmax(torch.stack([torch.zeros_like(help_logit), help_logit], -1), -1)
        rest = (v[..., 32:].view(n, m, 2, 3, 3) + self.prior).log_softmax(-1)
        byclock = rest.index_select(2, self.v).index_select(3, self.result)
        elapsed = torch.cat([actor[..., :1], (actor[..., 1:, None] + helper).flatten(3)], -1)
        return (victim[..., None, None] + elapsed[..., None] + byclock).flatten(2), win


def coarse(x):
    q = x[..., :84].reshape(-1, 4, 7, 3)
    a = np.concatenate([q[:, :, :1], q[:, :, 1:].reshape(-1, 4, 3, 2, 3).sum(2)], 2)
    b = np.concatenate([a[:, :1], a[:, 1:].sum(1, keepdims=True)], 1)
    return np.c_[b.reshape(-1, 18), x[:, -1]]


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

    y = tensor(np.pad(z["win"].astype("f"), (0, 3 * n)))
    for s, choices in [(s, MAIN) for s in SPLITS] + [("strict", TEST)]:
        tr = z["train_" + s]
        te = z["test_" + s][:, i]
        assert not (tr[:, i] & te).any()
        split = (np.pad(tr, ((0, 0), (0, 3 * n))), np.pad(np.tile(te, (1, 3)), ((0, 0), (len(aug) - 3 * n, 0))))
        offset = tensor(np.zeros(split[0].shape, "f"))
        for key in choices:
            start = time.monotonic()
            code = tensor(np.pad(labels(z, key), (0, 3 * n)))
            role = features(z, key)[aug]
            context = np.c_[z["cost"][aug], bucket]
            x = tensor(
                np.concatenate([role, np.broadcast_to(context[:, None], (*role.shape[:2], context.shape[1]))], 2)
            )
            pred = torch.stack([fit(x, live, y, code, split, key, seed, offset, Order) for seed in SEEDS]).mean(0)
            p = coarse(pred.cpu().numpy()).reshape(3, n, 19).transpose(1, 0, 2)
            assert np.isfinite(p).all()
            np.testing.assert_allclose(p[:, :, :18].sum(2), 1, atol=2e-6)
            np.savez(path(s, key), r=z["r"][i], tick=z["tick"][i], v=z["v"][i], pred=p)
            print(s, key, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    run()
