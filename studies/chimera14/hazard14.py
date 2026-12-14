"""Test cumulative player availability and restrict its influence to swing direction."""

from functools import partial

import torch
from pairnet14 import STAGES, main, pair_inputs
from roster14 import BASE, balance, labels
from shared14 import Shared


def cumulative(logits):
    # Conditional probability of leaving play in each of six disjoint time intervals.
    hazard = logits - torch.tensor([5.0, 5.0, 4.3, 4.3, 4.3, 4.3], device=logits.device, dtype=logits.dtype)
    log_survival = torch.nn.functional.logsigmoid(-hazard).cumsum(-1)
    prob = -torch.expm1(log_survival)
    return prob.clamp_min(1e-12).log() - log_survival


def combine(raw, prob, mode):
    if mode == "separate":
        return raw
    forecast = balance(prob)
    base = raw[:, 1:4]
    if mode == "direction":
        # Preserve both the probability of continuing and total probability of a swing.
        sides = base[:, [0, 2]]
        q = forecast[:, [0, 2]]
        total = q.sum(1, keepdim=True)
        q = torch.where(total > 1e-8, q / total.clamp_min(1e-8), sides.softmax(1))
        split = torch.lerp(sides.softmax(1), q, 0.35)
        joint = split.clamp_min(1e-12).log() + sides.logsumexp(1, keepdim=True)
        return torch.cat([raw[:, :1], joint[:, :1], raw[:, 2:3], joint[:, 1:], raw[:, 4:]], 1)
    assert mode == "full"
    joint = torch.lerp(base.softmax(1), forecast, 0.35).clamp_min(1e-12).log() + base.logsumexp(1, keepdim=True)
    return torch.cat([raw[:, :1], joint, raw[:, 4:]], 1)


class Hazard(Shared):
    def __init__(self, *args, mode, **kwargs):
        super().__init__(*args, **kwargs)
        self.mode = mode

    def forward(self, c, x, alive):
        raw, player = super().forward(c, x, alive)
        if self.mode == "full":
            player = torch.cat([player[..., :5], cumulative(player[..., 5:])], -1)
        return combine(raw, player[:, :, -1].sigmoid() * alive, self.mode), player


RECIPES = {
    k: dict(**BASE, model_factory=partial(Hazard, mode=m), occurrence_weight=0.5, direction_weight=0.35)
    for k, m in [("rosterSeparate", "separate"), ("rosterSplit", "direction"), ("rosterHazard", "full")]
}

if __name__ == "__main__":
    main(RECIPES, "hazard", STAGES, pair_inputs, extra_labels=labels)
