"""Sapphire. Learn response opportunities after a hypothetical casualty.

For each possible first pair, remove that victim. Score remaining
matchups in both directions. Group follow-up pressure on the shooter,
on the shooter's teammates, and on the first victim's surviving side.
Feed these group sums through logarithms into the three corresponding
relative logits. The shooter can only be lost if named on the first
event. A learned base handles all other causes of numerical change.
Shared access to Ruby's projected lines. Pressure vs Local on
four-state Brier at the original one-player advantage. Local disables
the interaction updates. Pool leaves the potential victim available.
Static repeats present sight for the new channels. Development only.
"""

import torch
from rubymove16 import inputs as views
from rubynet16 import DEVICE
from sapphirenet16 import OUT, Relay, run
from torch import nn
from torch.nn import functional as F

MAIN = ("pressure", "localpair")
TEST = ("pool", "static")


def path(s, key):
    return OUT / f"sapphirespan-{s}-{key}-local.npz"


def inputs(z, key):
    return views(z, "static" if key == "static" else "motion")


class Span(Relay):
    def __init__(self, n, da, de, dz, key):
        super().__init__(n, da, de, dz, key)
        self.response = nn.Parameter(torch.randn(n, 32, 6, device=DEVICE) * 0.05)
        self.use = nn.Parameter(torch.zeros(n, 1, 1, 1, 1, 3, 3, device=DEVICE))

    def event(self, h, a, live, op):
        n, m = live.shape[:2]
        legal = op.view(n, m, 2, 5, 5)
        raw = (h @ self.race).view(n, m, 2, 5, 5, 3, 5)
        misc = (a @ self.misc).view(n, m, 2, 5, 1, 3, 5)
        initial = torch.cat([raw, misc], 4)
        ok = torch.cat([legal, live.view(n, m, 2, 5, 1)], 4).reshape(n, m, 60)
        start = initial[..., 0].reshape(n, m, 60, 3).transpose(-1, -2)
        start = (start + 4 * self.bias + self.cost).masked_fill(~ok[:, :, None], -1.0e4)
        first = self.onset(start)
        # For (v,k), reverse potential is v's team firing on k.
        # Forward potential is k's team firing on surviving teammates of v.
        scores = (h @ self.response).view(n, m, 2, 5, 5, 3, 2)
        mass = (scores - 1.4).clamp(-10, 8).exp() * legal[..., None, None]
        r, e = mass.unbind(-1)

        def remove(q):
            return q.sum(3, keepdim=True) - q * (self.key != "pool")

        same = remove(r)
        total = same.sum(4, keepdim=True)
        other = total - same
        extend = remove(e).sum(4, keepdim=True).expand_as(same)
        terms = torch.stack([same, other, extend], -1).clamp_min(0).log1p()
        terms = terms * (0.3 + 3 * self.use) * (self.key != "localpair")
        adjust = F.pad(terms, (1, 0, 0, 0, 0, 1))
        fate = initial[..., 1:] + self.ending.view(3, 4) + adjust
        fate = fate.clone()
        fate[:, :, :, :, 5, :, 1] = -1.0e4
        follow = fate.log_softmax(-1).reshape(n, m, 60, 3, 4).transpose(2, 3).flatten(2, 3)
        paired = first[..., :180, None] + follow
        return torch.cat([paired.flatten(-2), first[..., 180:]], -1).unsqueeze(2)


if __name__ == "__main__":
    run(MAIN, TEST, path, Span, build=inputs)
