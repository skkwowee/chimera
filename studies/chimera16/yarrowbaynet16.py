"""Yarrowbay. Predict the player response to a new opposing line.

On outside players at impact, forecast the first sampled new screen
contact within two seconds, then the first direction of damage between
these two players only within 32 ticks, then the outcome by +192. Use
six endings and a no-contact state. All labels after impact are training
and scoring only. The main test on strict development clocks is ending
Brier for Chain vs Parallel, holding target weights, inputs and duration
fixed. Parallel also predicts contact and damage, but the ending does not
condition on damage direction. Flat removes both conditioning steps. An
additional discharge forecast preserves comparison with Xylia.

Chain and Parallel predict 30 contact states plus no contact. Pair
features are shared over time and visibility with separate intercepts.
Chain additionally learns how outgoing, incoming and neither shift the
six conditional ending logits. Integrate all possible paths for held
clocks. No held selection of training duration, no player IDs.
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
from xylianet16 import SEEDS, SPLITS, data, fit, inputs, labels, splits, tensor
from xyliareact16 import cue, target
from yarrowbaylabel16 import LABEL

MAIN = ("chain", "parallel", "flat")
TEST = ("solo", "nosound", "old", "wrong", "team", "pool")


def path(s, key):
    return OUT / f"yarrowbaynet-{s}-{key}-local.npz"


def ending(t, v, b):
    dt = t["dt"]
    n = len(dt)
    killers = b["gun"].reshape(n, 10, 5)
    payer = killers.argmin(-1) + 5 * (1 - np.arange(10) // 5)
    traded = (killers.min(-1) == dt) & (dt > v["kill"]) & (dt <= v["kill"] + 128) & (dt <= 192)
    traded &= np.take_along_axis(dt, payer, axis=1) > dt
    had = v["opp"] < 5
    dead = dt <= 192
    made = (v["kill"] >= v["dt"]) & (v["kill"] <= 192)
    lost = (v["die"] >= v["dt"]) & (v["die"] <= 192)
    assert not (made & lost).any()
    return np.select([~had, made & ~dead, made & traded, made & dead, lost, dead], [6, 1, 4, 5, 2, 3], default=0)


class Chain(Exchange):
    def __init__(self, n, da, de, dz, key):
        super().__init__(n, da, de, dz, key)
        self.state = nn.Parameter(torch.randn(n, 32, 18, device=DEVICE) * 0.044)
        self.choice = nn.Parameter(torch.randn(n, 24, 12, device=DEVICE) * 0.06)
        self.phase = nn.Parameter(torch.zeros(n, 1, 1, 6, 12, device=DEVICE))
        self.impact = nn.Parameter(torch.zeros(n, 1, 1, 3, 6, device=DEVICE))

    def forward(self, x, e, z, live, op, offset):
        main, h, a = self.encode(x, e, z, live, op, offset)
        n, m = live.shape[:2]
        pair = (h @ self.state).view(n, m, 10, 5, 18)
        legal = offset[..., 1:].view(n, m, 10, 5) > 0
        odds = (pair[..., :6] - 4.5).masked_fill(~legal[..., None], -1.0e4).flatten(-2)
        clock = F.pad(odds, (0, 1)).log_softmax(-1)
        player = (a @ self.choice).view(n, m, 10, 12)
        return main, clock, pair[..., 6:], player

    def loss(self, out, y, actor, hit, live, op):
        main, clock, pair, player = out
        standing = super().loss(main, y, actor[..., :3], hit, live, op)
        mark, turn, gun, finish = actor[..., 3:].unbind(-1)
        timing = -clock.gather(-1, mark[..., None]).squeeze(-1)

        def gather(x, k):
            return (
                x.expand(-1, *k.shape[1:], -1, -1)
                .gather(-2, k[..., None, None].expand(*k.shape, 1, x.shape[-1]))
                .squeeze(-2)
            )

        z = player
        if self.key not in ("pool", "flat"):
            z = z + gather(pair, (mark // 6).clamp_max(4)) + gather(self.phase, mark % 6)
        harm, fire, end = z.split([3, 3, 6], -1)
        if self.key not in ("parallel", "flat"):
            end = end + 7 * gather(self.impact, turn.clamp_max(2))

        def ce(x, k):
            if self.key == "flat":
                x = F.pad(x - 3.4, (0, 1))
            return -x.log_softmax(-1).gather(-1, k.clamp_max(x.shape[-1] - 1)[..., None]).squeeze(-1)

        follow = ce(harm, turn) + 0.48 * ce(fire, gun) + ce(end, finish)
        if self.key != "flat":
            follow = follow * (mark < 30)
        return standing + ((0.7 * timing + 0.5 * follow) * live).sum(2).mean(1).sum()

    def predict(self, out, offset, live, op):
        main, clock, pair, player = out
        p = super().predict(main, offset, live, op)
        mass = clock.exp()
        if self.key == "flat":
            values = [F.pad(x - 3.4, (0, 1)).softmax(-1) for x in player.split([3, 3, 6], -1)]
            joint = player.new_zeros((*player.shape[:-1], 18))
        else:
            z = player[..., None, :]
            if self.key != "pool":
                z = (pair.unsqueeze(-2) + self.phase.unsqueeze(3) + z.unsqueeze(-2)).flatten(-3, -2)
            harm, fire, end = z.split([3, 3, 6], -1)
            harm = harm.softmax(-1)
            fire = fire.softmax(-1)
            end = end.unsqueeze(-2)
            if self.key != "parallel":
                end = end + 7 * self.impact.unsqueeze(3)
            mix = mass[..., :30, None]
            union = ((mix * harm).unsqueeze(-1) * end.softmax(-1)).sum(-3)
            joint = union.flatten(-2)
            values = [
                torch.cat([x, mass[..., 30:]], -1) for x in ((mix * harm).sum(-2), (mix * fire).sum(-2), union.sum(-2))
            ]
        extra = torch.cat([mass, *values, joint], -1)
        return torch.cat([p, (extra * live[..., None]).flatten(2)], -1)


def main():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    t, u, b, route, h = data()
    d = development()[0]
    with np.load(LABEL) as f:
        v = dict(f)
    np.testing.assert_array_equal(t["e"], v["e"])
    y, a, hit = labels(t, b, h)
    finish = ending(t, v, b)
    print("endings", np.bincount(finish.ravel()), flush=True)
    truth = y, torch.cat([a, tensor(np.stack([target(v), v["pair"], v["turn"], finish], -1))], -1), hit
    valid = cue(t)
    for s in (*SPLITS, "clean"):
        prior = tensor(u[s])
        shift = torch.cat([prior, tensor(valid).expand(len(prior), -1, -1)], -1)
        split = splits(d, t, s)
        for key in MAIN + (TEST if s == "strict" else ()):
            now = time.monotonic()
            args = inputs(t, u, b, route, key)
            p = (
                torch.stack([fit(args, truth, shift, split, key, seed, model_type=Chain) for seed in SEEDS])
                .mean(0)
                .cpu()
                .numpy()
            )
            assert p.shape == (len(t["r"]), 1181) and np.isfinite(p).all()
            extra = p[:, 541:].reshape(-1, 10, 64)
            for i, j in ((0, 31), (31, 35), (35, 39), (39, 46)):
                np.testing.assert_allclose(extra[:, :, i:j].sum(-1), t["live"], atol=2.0e-6)
            assert not extra[:, :, :30].reshape(len(p), 50, 6)[~valid].any()
            if key != "flat":
                joint = extra[..., 46:].reshape(len(p), 10, 3, 6)
                np.testing.assert_allclose(joint.sum(-1), extra[..., 31:34], atol=2.0e-6)
                np.testing.assert_allclose(joint.sum(-2), extra[..., 39:45], atol=2.0e-6)
            np.savez(path(s, key), e=t["e"], r=t["r"], pred=p)
            print(s, key, round(time.monotonic() - now, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    main()
