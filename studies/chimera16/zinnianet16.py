"""Zinnia. Forecast both halves of a lethal exchange from an injury tick.

For each living player D predict the identity of a gun killer A and
time of death in ticks 1..31, 32..63, 64..127, 128..192 or none.
After that death, find the first gun kill between A and one of D's
teammates C, through another 128 ticks capped at +192. A repeat means
A kills C. A return means C kills A and survives that tick. Ties and
no qualifying response count as no response. Earlier kills by D or
other kills by either side before the death do not erase the example.

Primary is summed Brier on strict development for the named sequence
(A, C, role or null) averaged first over bystanders living at impact.
Compare Timed to Flat, directly predicting the entire response, with
shared edge encoders, identical labels and an auxiliary death forecast.
Untimed keeps the killer conditioning but omits the clock. Forecasts
integrate all legal paths. Held outcomes only enter evaluation.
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

MAIN = ("timed", "flat", "untimed")
TEST = ("solo", "nosound", "old", "wrong", "team", "local", "blind")


def path(s, key):
    return OUT / f"zinnianet-{s}-{key}-local.npz"


def truth(t, b):
    n = len(t["e"])
    gun = b["gun"]
    pos = gun.reshape(n, 10, 5)
    fatal = pos.min(-1)
    enemy = pos.argmin(-1)
    assert ((pos == fatal[..., None]).sum(-1)[fatal <= 192] == 1).all()
    stage = np.searchsorted([32, 64, 128], fatal, side="right")
    mark = np.where(fatal <= 192, 4 * enemy + stage, 20)
    i = np.arange(10)
    idx = 5 * (5 * (i // 5)[:, None] + np.arange(5)) + enemy[..., None]
    row = np.arange(n)[:, None, None]
    ans = np.stack([gun[row, idx], gun[row, REV[idx]]], -1)
    mask = (ans > fatal[..., None, None]) & (ans <= np.minimum(fatal + 128, 192)[..., None, None])
    lag = np.where(mask, ans, 999).reshape(n, 10, 10)
    dt = lag.min(-1)
    pick = lag.argmin(-1)
    helper = 5 * (i // 5) + pick // 2
    ok = (dt < 999) & ((lag == dt[..., None]).sum(-1) == 1)
    ok &= (pick % 2 == 0) | (np.take_along_axis(t["dt"], helper, axis=1) > dt)
    role = np.where(ok, pick, 10)
    assert (helper[ok] != np.broadcast_to(i, ok.shape)[ok]).all()
    assert np.take_along_axis(t["live"], helper, axis=1)[ok].all()
    return dict(mark=mark, role=role, dt=dt, fatal=fatal, helper=helper, enemy=enemy + 5 * (1 - i // 5))


class Reply(Exchange):
    def __init__(self, n, da, de, dz, key):
        super().__init__(n, da, de, dz, key)
        self.seq = nn.Parameter(torch.randn(n, 32, 8, device=DEVICE) * 0.050)
        self.bias = nn.Parameter(torch.zeros(n, 1, 1, 1, 4, 1, 2, device=DEVICE))
        self.back = tensor(REV)
        self.other = ~torch.eye(5, dtype=torch.bool, device=DEVICE).repeat(2, 1)

    def forward(self, x, e, z, live, op, offset):
        main, h, _ = self.encode(x, e, z, live, op, offset)
        n, m = live.shape[:2]
        raw = (h @ self.seq).view(n, m, 50, 8)
        a = raw.view(n, m, 10, 5, 8)
        risk = (a[..., :4] - 4.65).masked_fill(~op.view(n, m, 10, 5, 1), -1.0e4)
        death = F.pad(risk.flatten(-2), (0, 1)).log_softmax(-1)
        choice = raw[..., 4:6] + raw.index_select(2, self.back)[..., 6:8]
        c = choice.view(n, m, 2, 5, 5, 2).transpose(3, 4)
        eligible = live.view(n, m, 2, 1, 5)
        if self.key == "blind":
            w = eligible[..., None]
            c = ((w * c).sum(-2, keepdim=True) / w.sum(-2, keepdim=True).clamp_min(1)).expand_as(c)
        other = c.unsqueeze(3).expand(n, m, 2, 5, 5, 5, 2).reshape(n, m, 10, 5, 5, 2)
        keep = eligible.expand(n, m, 2, 5, 5).reshape(n, m, 10, 5) & self.other
        valid = keep.unsqueeze(-2) & op.view(n, m, 10, 5, 1)
        reply = (other + 0.55 * a[..., 4:6].unsqueeze(-2)).masked_fill(~valid[..., None], -1.0e4)
        if self.key == "flat":
            follow = F.pad((reply - 5.3).flatten(-3), (0, 1)).log_softmax(-1)
        else:
            delta = self.bias * (0 if self.key == "untimed" else 10)
            r = reply.unsqueeze(-3) + delta
            follow = F.pad((r - 3.4).flatten(-2), (0, 1)).log_softmax(-1)
        return main, death, follow

    def loss(self, out, y, actor, hit, live, op):
        main, death, follow = out
        score = super().loss(main, y, actor[..., :3], hit, live, op)
        mark, role = actor[..., 3:].unbind(-1)
        base = -death.gather(-1, mark[..., None]).squeeze(-1)
        if self.key == "flat":
            joint = torch.where(role < 10, (mark // 4) * 10 + role, 50)
            add = -follow.gather(-1, joint[..., None]).squeeze(-1)
        else:
            idx = mark.clamp_max(19) * 11 + role
            add = -follow.flatten(-3).gather(-1, idx[..., None]).squeeze(-1) * (mark < 20)
        return score + (0.75 * (base + add) * live).sum(2).mean(1).sum()

    def predict(self, out, offset, live, op):
        main, death, follow = out
        p = super().predict(main, offset, live, op)
        d = death.exp()
        if self.key == "flat":
            joint = follow.exp()[..., :50]
        else:
            joint = (d[..., :20].unflatten(-1, (5, 4)).unsqueeze(-1) * follow.exp()[..., :10]).sum(-2).flatten(-2)
        q = torch.cat([d, joint], -1) * live[..., None]
        return torch.cat([p, q.flatten(2)], -1)


def main():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    t, u, b, route, h = data()
    d = development()[0]
    v = truth(t, b)
    y, a, hit = labels(t, b, h)
    target = y, torch.cat([a, tensor(np.stack([v["mark"], v["role"]], -1))], -1), hit
    print("counts", np.bincount(v["role"].ravel()), flush=True)
    for s in (*SPLITS, "clean"):
        prior = tensor(u[s])
        split = splits(d, t, s)
        for key in MAIN + (TEST if s == "strict" else ()):
            now = time.monotonic()
            args = inputs(t, u, b, route, key)
            p = (
                torch.stack([fit(args, target, prior, split, key, seed, model_type=Reply) for seed in SEEDS])
                .mean(0)
                .cpu()
                .numpy()
            )
            assert p.shape == (len(t["r"]), 1251) and np.isfinite(p).all()
            q = p[:, 541:].reshape(-1, 10, 71)
            live = t["live"]
            np.testing.assert_allclose(q[..., :21].sum(-1), live, atol=2.0e-6)
            assert not q[~live].any()
            pair = q[..., 21:].reshape(len(p), 10, 5, 5, 2)
            assert not pair[:, np.arange(10), :, np.arange(10) % 5].any()
            assert (q[..., 21:].sum(-1) <= 1.000002).all()
            if key != "flat":
                assert (pair.sum((-1, -2)) <= q[..., :20].reshape(len(p), 10, 5, 4).sum(-1) + 2.0e-6).all()
            np.savez(path(s, key), e=t["e"], r=t["r"], pred=p)
            print(s, key, round(time.monotonic() - now, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    main()
