"""Camellia. A player's first damage exchange and what happens next.

Primary strict development summed Brier for players outside the starting
injury. Require one full second before the first opposing firearm HP
exchange, with a unique opponent and direction, then name a fate through
three seconds from impact. Forecast at impact. Compare a conditional
clock, pair and fate model with one direct distribution over exactly the
same cases with the same encoder and auxiliary targets. Direct also
uses a flat law for auxiliary timing. Camelliapair Flat retains the
conditional auxiliary laws to isolate the main comparison. Earlier hits,
ties and absent exchanges are null when scoring delayed outcomes.

Fate 0 or 1 means the player or opponent kills the other by gun and
lives to the horizon. 2 or 3 means the same kill followed by a trade
within two seconds of it and by the horizon, with a surviving trader on
that tick. 4 means both survive. 5 covers all other cases, including a
third party killing one before the duel is resolved. No future actions
are used in features. A kill need not be the next event in the round.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import time

import numpy as np
import torch
from history16 import OUT, development
from torch import nn
from torch.nn import functional as F
from willowfinnet16 import DEVICE, REV, Exchange
from xylianet16 import SEEDS, SPLITS, data, fit, inputs, labels, splits, tensor

MAIN = ("chain", "direct", "single")
TEST = ("solo", "swap", "still", "nosound", "wrong", "team", "old", "local")


def path(s, key):
    return OUT / f"camellianet-{s}-{key}-local.npz"


def outcomes(t, b):
    actor, dt = b["actor"], b["touch"]
    row = np.arange(len(actor))[:, None]
    me = np.broadcast_to(np.arange(10), actor.shape)
    opp = 5 * (1 - me // 5) + actor % 5
    known = actor < 10
    assert np.all((dt[known] > 0) & (dt[known] <= 192))
    gun = b["gun"].reshape(-1, 10, 5)
    death = t["dt"]
    killer = 5 * (1 - me // 5) + gun.argmin(-1)
    revenge = (gun.min(-1) <= 192) & (death[row, killer] > death)

    def fight(a, c):
        who = gun[row, c, a % 5]
        ok = known & (who <= 192)
        assert (who[ok] >= dt[ok]).all()
        safe = ok & (death[row, a] > 192)
        traded = ok & revenge[row, a] & (death[row, a] > who) & (death[row, a] <= who + 128)
        return safe, traded

    a, c = fight(me, opp)
    b0, d = fight(opp, me)
    alive = (death > 192) & (death[row, opp] > 192)
    assert (a.astype(int) + b0 + c + d + alive <= 1).all()
    result = np.select([a, b0, c, d, alive], range(5), default=5)
    stage = np.searchsorted([32, 64, 128], dt, side="right")
    y = np.where(known, stage * 60 + actor * 6 + result, 240)
    return dict(y=y, stage=stage, opp=opp, dt=dt, actor=actor, fate=result, valid=known, late=known & (dt >= 64))


class Contact(Exchange):
    def __init__(self, n, da, de, dz, key):
        super().__init__(n, da, de, dz, key)

        def w(k):
            return nn.Parameter(torch.randn(n, 32, k, device=DEVICE) * 0.056)

        self.pace = w(8)
        self.result = w(12)
        self.time = nn.Parameter(torch.zeros(n, 1, 1, 4, 2, 1, 6, device=DEVICE))
        self.reverse = tensor(REV)

    def adjust(self, pace, fate):
        return pace, fate

    def forward(self, x, e, z, live, op, offset):
        main, h, _ = self.encode(x, e, z, live, op, offset)
        n, m = live.shape[:2]
        pace = (h @ self.pace).view(n, m, 10, 5, 4, 2).permute(0, 1, 2, 4, 5, 3)
        pace = pace.masked_fill(~op.view(n, m, 10, 1, 1, 5), -1e4)
        a = (h @ self.result).view(n, m, 50, 2, 6)
        other = a.index_select(2, self.reverse).flip(3)
        fate = (a + 0.5 * other).view(n, m, 10, 5, 2, 6).transpose(3, 4).unsqueeze(3)
        fate = fate + (0 if self.key == "single" else 9) * self.time
        pace, fate = self.adjust(pace, fate)
        hazard = pace.flatten(-2) - 4.25
        if self.key in ("direct", "flat"):
            law = F.pad((hazard[..., None] + fate.flatten(4, 5) - 1.79).flatten(-3), (0, 1)).log_softmax(-1)
        else:
            choice = F.pad(hazard, (0, 1)).log_softmax(-1)
            rest = choice[..., 10]
            past = F.pad(rest[..., :-1].cumsum(-1), (1, 0))
            joint = (choice[..., :10] + past[..., None])[..., None] + fate.flatten(4, 5).log_softmax(-1)
            law = torch.cat([joint.flatten(-3), rest.sum(-1, keepdim=True)], -1)
        return main, law

    def loss(self, out, y, actor, hit, live, op):
        main, law = out
        core = super().loss(main, y, actor[..., :3], hit, live, op)
        hitloss = -law.gather(-1, actor[..., 3:4]).squeeze(-1)
        return core + (0.86 * hitloss * live).sum(2).mean(1).sum()

    def predict(self, out, offset, live, op):
        main, law = out
        p = super().predict(main, offset, live, op)
        joint = law[..., :240].exp().view(*live.shape, 4, 10, 6) * live[..., None, None, None]
        # Retain the two late bins and the marginal over all four.
        q = torch.cat([joint[..., 2:, :, :], joint.sum(-3, keepdim=True)], -3)
        return torch.cat([p, q.flatten(2)], -1)


def run(keys, controls, model, dest):
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    t, u, b, route, h = data()
    d = development()[0]
    v = outcomes(t, b)
    y, a, hit = labels(t, b, h)
    target = y, torch.cat([a, tensor(v["y"][..., None])], -1), hit
    print("fates", np.bincount(v["fate"][v["late"]]), flush=True)
    for s in (*SPLITS, "clean"):
        prior = tensor(u[s])
        split = splits(d, t, s)
        for key in keys + (controls if s == "strict" else ()):
            now = time.monotonic()
            args = inputs(t, u, b, np.zeros_like(route) if key == "still" else route, key)
            p = (
                torch.stack([fit(args, target, prior, split, key, seed, model_type=model) for seed in SEEDS])
                .mean(0)
                .cpu()
                .numpy()
            )
            assert p.shape == (len(t["r"]), 2341) and np.isfinite(p).all()
            q = p[:, 541:].reshape(-1, 10, 3, 10, 6)
            assert not q[~t["live"]].any()
            assert q.min() >= 0 and q[:, :, -1].sum((2, 3)).max() <= 1.000002
            assert (q[:, :, :2].sum(2) <= q[:, :, 2] + 2e-6).all()
            assert (
                not q.reshape(-1, 10, 3, 2, 5, 6)
                .transpose(0, 1, 4, 2, 3, 5)[~args[4].cpu().numpy().reshape(-1, 10, 5)]
                .any()
            )
            np.savez(dest(s, key), e=t["e"], r=t["r"], pred=p)
            print(s, key, round(time.monotonic() - now, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    run(MAIN, TEST, Contact, path)
