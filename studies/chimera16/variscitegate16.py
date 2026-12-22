"""Variscite. Separate finding a later fight from warning in time.

Predict the first unique gun injury pair early, then later conditional
on no early resolution. For a later pair estimate the chance neither
player discharged a gun before +64. Split learns this directly from
the matchup. Gate adds an auxiliary forecast of a quiet first second
for each survivor. Add the log odds of the two marginal estimates'
product to the learned clean logit, stopping gradients through that
offset. This is a feature for the conditional estimate, not a claim
of independence. Aux keeps the extra supervision alone. Peer rotates
the estimated quiet rates among live teammates. Development only.
"""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from variscitenet16 import DEVICE, OUT, Encounter, K, V, run, task, tensor

MAIN = ("gate", "split")
TEST = ("aux", "cycle")


def path(s, key):
    return OUT / f"variscitegate-{s}-{key}-local.npz"


def labels(z, v, t):
    y, actor, hit = task(z, v, t)
    with np.load(OUT / "popfire-local.npz") as f:
        ev = f["events"]
    lo, hi = np.searchsorted(ev[:, 0], [z["r"], z["r"] + 1])
    ready = z["live"].copy()
    for j in np.flatnonzero(z["active"]):
        _, tick, a, b, w, k, hp = ev[lo[j] : hi[j]].T
        dt = tick - z["tick"][j]
        gun = (w > 0) & (a >= 0) & (dt > 0) & (dt < 64)
        hitgun = gun & (b >= 0) & (a // 5 != b // 5) & (k == 0) & (hp > 0)
        ready[j, a[hitgun | (gun & (k == 2))]] = False
        ready[j, b[hitgun]] = False
    ids = np.flatnonzero(np.isin(t["phase"], [1, 2]))
    e = t["edge"][ids]
    np.testing.assert_array_equal(ready[ids, V[e]] & ready[ids, K[e]], t["phase"][ids] == 2)
    return y, actor, torch.cat([hit, tensor(ready.astype(int))], 1)


class Follow(Encounter):
    def __init__(self, n, da, de, dz, key):
        super().__init__(n, da, de, dz, key)
        self.fire = nn.Parameter(torch.randn(n, 24, 1, device=DEVICE) * 0.07)
        self.offset = nn.Parameter(torch.zeros(n, 1, 1, device=DEVICE))
        self.order = tensor((np.arange(5)[:, None] + np.arange(1, 6)) % 5)

    def event(self, h, a, live, op):
        n, m = live.shape[:2]
        silent = (a @ self.fire).view(n, m, 10) + 4 * self.offset
        rate = silent.detach().sigmoid()
        if self.key == "cycle":
            alt = live.view(n, m, 2, 5)[..., self.order].long().argmax(-1)
            use = self.order[None, None, None].expand(n, m, 2, 5, 5).gather(-1, alt[..., None]).squeeze(-1)
            rate = rate.view(n, m, 2, 5).gather(-1, use).flatten(-2)
        prior = (rate.index_select(-1, self.dv) * rate.index_select(-1, self.dk)).clamp(0.01, 0.99)
        raw = (h @ self.pairing).view(n, m, 50, 3, 9).transpose(2, 3)
        score = raw[..., 0] + 4 * self.bias
        symmetric = 0.5 * (score + score.index_select(-1, self.reverse))
        clock = (symmetric[:, :, :2, :25] + self.cost[:2] + 0.69).masked_fill(~op[:, :, None, :25], -1.0e4)
        clock[:, :, 1] = clock[:, :, 1] + 1.2
        q = self.onset(clock)
        clean = symmetric[:, :, 2, :25] + torch.logit(prior[:, :, :25]) * (self.key in ("gate", "cycle"))
        late = q[..., 25:50]
        one = torch.stack([q[..., :25], late + F.logsigmoid(-clean), late + F.logsigmoid(clean)], -2)
        both = torch.cat([one, one.index_select(-1, self.reverse[25:])], -1)
        direction = raw[..., 1]
        logpair = both + F.logsigmoid(direction - direction.index_select(-1, self.reverse))
        branch = logpair[..., None] + (raw[..., 2:] + self.last).log_softmax(-1)
        law = torch.cat([branch.flatten(-3), q[..., -1:]], -1).unsqueeze(2)
        return law, silent

    def forward(self, *args):
        (law, silent), hp, gun, unit, _, win = super().forward(*args)
        return law, hp, gun, unit, silent, win

    def loss(self, out, y, actor, hit, live, op):
        base = super().loss(out, y, actor, hit[..., :1], live, op)
        b = F.binary_cross_entropy_with_logits(out[4], hit[..., 1:].float(), reduction="none")
        return base + 0.55 * (self.key != "split") * (b * live).sum(-1).mean(1).sum()


if __name__ == "__main__":
    run(MAIN, TEST, path, Follow, make_task=labels)
