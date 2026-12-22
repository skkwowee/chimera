"""Xylia. Screen opportunity, response and outcome at the injury clock.

Predict the first sampled new opposing line, direction and half-open
time bin (before 1s or 1..2s), classify response in the next .5s and
the player's fate by 3s. Joint conditions on all 30 contact states,
averaging over all possibilities plus no contact at inference. Flat
predicts the same state as an auxiliary task but predicts reaction and
fate in parallel, including no contact. Pool conditions on occurrence
alone. Primary strict outside-player reaction including no contact vs
Flat. Restrict potential new contacts only with observed impact masks.
No samples after impact or their labels enter the forward pass.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import time

import numpy as np
import torch
from history16 import OUT, development
from torch import nn
from torch.nn import functional as F
from willowfinnet16 import DEVICE, Exchange
from xylialabel16 import LABEL
from xylianet16 import REV, SEEDS, SPLITS, K, V, data, fit, inputs, labels, splits, tensor
from xylianet16 import path as base

MAIN = ("joint", "flat")
TEST = ("pool", "solo", "nosound")


def path(s, key):
    return OUT / f"xyliareact-{s}-{key}-local.npz"


def cue(t):
    seen = t["geom"][:, 3, V, K, 3] > 0
    return t["live"][:, V] & t["live"][:, K] & ~seen & ~seen[:, REV]


def target(v):
    return np.where(v["opp"] < 5, 6 * v["opp"] + 2 * v["status"] + (v["dt"] >= 64), 30)


class Reaction(Exchange):
    def __init__(self, n, da, de, dz, key):
        super().__init__(n, da, de, dz, key)
        self.state = nn.Parameter(torch.randn(n, 32, 13, device=DEVICE) * 0.046)
        self.choice = nn.Parameter(torch.randn(n, 24, 7, device=DEVICE) * 0.06)
        self.bias = nn.Parameter(torch.zeros(n, 1, 1, 6, 7, device=DEVICE))

    def forward(self, x, e, z, live, op, offset):
        main, h, a = self.encode(x, e, z, live, op, offset)
        n, m = live.shape[:2]
        pair = (h @ self.state).view(n, m, 10, 5, 13)
        legal = offset[..., 1:].view(n, m, 10, 5) > 0
        odds = (pair[..., :6] - 4.5).masked_fill(~legal[..., None], -1.0e4).flatten(-2)
        clock = F.pad(odds, (0, 1)).log_softmax(-1)
        player = (a @ self.choice).view(n, m, 10, 7)
        return main, clock, pair[..., 6:], player

    def response(self, pair, player):
        return (pair.unsqueeze(-2) + self.bias.unsqueeze(3) + player[..., None, None, :]).flatten(-3, -2)

    def loss(self, out, y, actor, hit, live, op):
        main, clock, pair, player = out
        risk = super().loss(main, y, actor[..., :3], hit, live, op)
        mark, turn, fate = actor[..., 3:].unbind(-1)
        timing = -clock.gather(-1, mark[..., None]).squeeze(-1)
        if self.key == "flat":
            fire = F.pad(player[..., :3] - 3.0, (0, 1))
            end = F.pad(player[..., 3:] - 3.0, (0, 1))
        else:
            if self.key == "pool":
                q = player
            else:
                q = (
                    self.response(pair, player)
                    .gather(-2, mark.clamp_max(29)[..., None, None].expand(-1, -1, -1, 1, 7))
                    .squeeze(-2)
                )
            fire = q[..., :3]
            end = q[..., 3:]

        def ce(x, label):
            return -x.log_softmax(-1).gather(-1, label.clamp_max(x.shape[-1] - 1)[..., None]).squeeze(-1)

        follow = ce(fire, turn) + 0.7 * ce(end, fate)
        if self.key != "flat":
            follow = follow * (mark < 30)
        return risk + ((0.7 * timing + 0.5 * follow) * live).sum(2).mean(1).sum()

    def predict(self, out, offset, live, op):
        main, clock, pair, player = out
        p = super().predict(main, offset, live, op)
        mass = clock.exp()
        q = self.response(pair, player)

        def combine(k):
            if self.key == "flat":
                return F.pad(player[..., k] - 3.0, (0, 1)).softmax(-1)
            if self.key == "pool":
                val = mass[..., :30].sum(-1, keepdim=True) * player[..., k].softmax(-1)
            else:
                val = (mass[..., :30, None] * q[..., k].softmax(-1)).sum(-2)
            return torch.cat([val, mass[..., 30:]], -1)

        extra = torch.cat([mass, combine(slice(0, 3)), combine(slice(3, 7))], -1)
        return torch.cat([p, (extra * live[..., None]).flatten(2)], -1)


def main():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    t, u, b, route, h = data()
    d = development()[0]
    with np.load(LABEL) as f:
        v = dict(f)
    np.testing.assert_array_equal(v["e"], t["e"])
    allowed = cue(t)
    np.testing.assert_array_equal(v["ok"], allowed)
    y, a, hit = labels(t, b, h)
    truth = y, torch.cat([a, tensor(np.stack([target(v), v["turn"], v["fate"]], -1))], -1), hit
    for s in (*SPLITS, "clean"):
        split = splits(d, t, s)
        prior = tensor(u[s])
        shift = torch.cat([prior, tensor(allowed).expand(len(prior), -1, -1)], -1)
        if s == "strict":
            args = inputs(t, u, b, route, "both")
            check = (
                torch.stack([fit(args, (y, a, hit), prior, split, "both", seed) for seed in SEEDS])
                .mean(0)
                .cpu()
                .numpy()
            )
            with np.load(base(s, "both")) as f:
                np.testing.assert_array_equal(check, f["pred"])
            print("base matched", flush=True)
        for key in MAIN + (TEST if s == "strict" else ()):
            now = time.monotonic()
            args = inputs(t, u, b, route, key)
            p = (
                torch.stack([fit(args, truth, shift, split, key, seed, model_type=Reaction) for seed in SEEDS])
                .mean(0)
                .cpu()
                .numpy()
            )
            assert p.shape == (len(t["r"]), 941) and np.isfinite(p).all()
            extra = p[:, 541:].reshape(-1, 10, 40)
            for i, j in ((0, 31), (31, 35), (35, 40)):
                np.testing.assert_allclose(extra[:, :, i:j].sum(-1), t["live"], atol=2.0e-6)
            assert not extra[:, :, :30].reshape(len(p), 50, 6)[~allowed].any()
            np.savez(path(s, key), e=t["e"], r=t["r"], pred=p)
            print(s, key, round(time.monotonic() - now, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    main()
