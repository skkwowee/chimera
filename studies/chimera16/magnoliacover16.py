"""Magnolia. When a teammate trades, who else fires?

Forecast another opponent making a return and the focal opponent
acting before or on the tick of that return. Exclude the player
getting credit from each of these five event labels. Condition each
role on the predicted timing of a teammate's return. Integrate across
both windows for prediction. Only during training use the reported
source and time to pick conditional targets. All ten slots. No extra
credit for a teammate shooting after the lethal tick. The ally shot
can be aimed anywhere, including away from the fight.

Exploratory primary strict Brier per live opponent for a noncredited
shot and a trade of the original killer. Compare with recovering that
event from Bound by subtraction. Confirm that every known shooter had
a recorded shot and hit. Common removes timing from the role branch.
"""

import numpy as np
import torch
from magnolianet16 import DEVICE, OUT, Reply, logp, run, tensor
from torch import nn
from torch.nn import functional as F

MAIN = ("cover",)
TEST = ("common", "quiet", "peer")


def path(s, key):
    return OUT / f"magnoliacover-{s}-{key}-local.npz"


class Cover(Reply):
    def __init__(self, n, da, de, dz, key):
        super().__init__(n, da, de, dz, key)
        self.role = nn.Parameter(torch.randn(n, 32, 10, device=DEVICE) * 0.06)
        self.time_bias = nn.Parameter(torch.zeros(n, 1, 1, 1, 2, 5, device=DEVICE))
        self.initial = tensor(np.array([2.0, -3.0, -2.0, -1.3, -3.0], "f"))
        self.index = tensor(np.arange(5))

    def forward(self, x, e, z, live, op, offset):
        core, h, a = self.encode(x, e, z, live, op, offset)
        n, m = live.shape[:2]
        active = op.view(n, m, 10, 5)
        r = (h @ self.follow).view(n, m, 10, 5, 12) + 5 * self.bias
        raw = r[..., :2].masked_fill(~active[..., None], -1.0e4).transpose(-2, -1).flatten(-2)
        law = F.pad(raw - 4.05, (0, 1)).log_softmax(-1)
        q = law[..., :10].exp().unflatten(-1, (2, 5)).transpose(-2, -1)
        secure = q * (r + self.prior_reply)[..., 2:4].sigmoid()
        safe = logp(torch.cat([secure.transpose(-2, -1).flatten(-2), 1 - secure.sum((-2, -1))[..., None]], -1))
        other = (q.sum(-2, keepdim=True) - q).clamp_min(0)
        roles = (h @ self.role).view(n, m, 10, 5, 2, 5) + 6 * self.time_bias + self.initial
        if self.key == "common":
            roles = roles.mean(-2, keepdim=True).expand_as(roles)
        v = (roles.sigmoid() * other[..., None]).sum(-2) * active[..., None]
        dmg = (h @ self.events).view(n, m, 50, 8).masked_fill(~op[..., None], -1.0e4)
        touch = F.pad(dmg.view(n, m, 10, 5, 8).transpose(-2, -1).flatten(-2) - 4.8, (0, 1))
        return law, safe, v, touch, core[1], core[2], roles

    def loss(self, out, y, actor, hit, live, op):
        law, safe, v, touch, unit, value, roles = out
        tag, short, code, fire, fate = actor.unbind(-1)

        def ce(p, c):
            return -p.gather(-1, c[..., None]).squeeze(-1)

        aux = (
            0.52 * ce(touch.log_softmax(-1), code)
            + 0.24 * ce(unit[..., 5:8].log_softmax(-1), fire)
            + 0.3 * ce((unit[..., :5] + self.prior_end).log_softmax(-1), fate)
        )
        act = ce(law, tag) + 0.5 * ce(safe, short) + aux
        chosen = torch.where((tag < 5)[..., None, None], roles[..., 0, :], roles[..., 1, :])
        active = (tag < 10)[..., None] & (self.index != (tag % 5)[..., None]) & op.unflatten(-1, (10, 5))
        ce_role = F.binary_cross_entropy_with_logits(chosen, hit.float(), reduction="none").sum(-1)
        win = F.binary_cross_entropy_with_logits(value, y.float(), reduction="none")
        return ((act * live).sum(2) + 0.24 * (ce_role * active).sum((2, 3)) + 0.38 * win).mean(1).sum()

    def predict(self, out, offset, live, op):
        return super().predict(out[:6], offset, live, op)


if __name__ == "__main__":
    run(MAIN, TEST, path, Cover)
