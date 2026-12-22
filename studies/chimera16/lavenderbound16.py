"""Lavender. Train press-linked actions inside their feasible ranges.
A player can fire before a press only if one happens. Surviving
Ts require a contested press and each named CT is alive on their
own start. Shots and deaths in the next second require survival.
Impose these marginal bounds during training and evaluation. Do not
use a true event, starter or winner. Isolate stops the auxiliary loss
from backpropagating through the predicted press distribution.
Exploratory follow-up to Race. Primary survival versus Race.
"""

import torch
from lavenderbank16 import labels
from lavendernet16 import OUT, Attempts, run

MAIN = ("bound",)
TEST = ("isolate",)


def path(s, key):
    return OUT / f"lavenderbound-{s}-{key}-local.npz"


class Bound(Attempts):
    width = 10

    def forward(self, x, e, z, live, op, offset):
        law, aux, value = super().forward(x, e, z, live, op, offset)
        prob = law[..., :150].exp().unflatten(-1, (5, 3, 2, 5))
        if self.key == "isolate":
            prob = prob.detach()
        who = prob.sum((3, 4, 5))
        contest = prob[:, :, :, :, 1].sum((2, 3, 4))[..., None]
        enter = who.sum(-1, keepdim=True)
        propensity, fire, hurt, nextshot, death = (aux[..., 5:] - 1.5).sigmoid().unbind(-1)
        alive = torch.cat([contest * propensity[:, :, :5], who + (enter - who) * propensity[:, :, 5:]], -1)
        bounded = torch.stack([alive, enter * fire, enter * hurt, alive * nextshot, alive * death], -1)
        return law, torch.cat([aux[..., :5], torch.logit(bounded.clamp(1.0e-6, 1 - 1.0e-6)) + 1.5], -1), value


if __name__ == "__main__":
    run(MAIN, TEST, path, Bound, auxiliary=labels)
