"""Learn how different teammates relate to the same opposing player."""

from functools import partial

import torch
from pairnet14 import STAGES, PairNet, main, pair_inputs
from torch import nn


class Shared(PairNet):
    def __init__(self, *args, aligned=True, **kwargs):
        super().__init__(*args, current=True, **kwargs)
        self.aligned = aligned
        self.update = nn.Sequential(nn.Linear(24, 24), nn.SiLU(), nn.Linear(24, 12))
        self.score = nn.Linear(12, 1)

    def partner_context(self, encoded, valid, mask):
        # For each i,j pair, average the other active teammates' embeddings for j.
        active = valid[:, :, :, None, None]
        summed = (encoded * active).sum(2, keepdim=True)
        count = active.sum(2, keepdim=True)
        other = (summed - encoded * active) / (count - active.long()).clamp_min(1)
        if not self.aligned:
            # Same parameters, but no correspondence across teammates' opponent slots.
            other = ((other * mask).sum(3, keepdim=True) / mask.sum(3, keepdim=True).clamp_min(1)).expand_as(other)
        return other

    def aggregate(self, encoded, valid, mask):
        other = self.partner_context(encoded, valid, mask)
        value = encoded + self.update(torch.cat([encoded, other], -1))
        weights = self.score(value).masked_fill(~mask, -torch.inf).softmax(3)
        pooled = (weights * value).sum(3)
        peak = value.masked_fill(~mask, -torch.inf).amax(3)
        return (torch.cat([pooled, peak], -1) * valid[..., None]).reshape(len(encoded), 10, 24)


RECIPES = {
    "shared": dict(kind="pool", rank_weight=0.2, exponent=1.0, model_factory=Shared),
    "unlinked": dict(kind="pool", rank_weight=0.2, exponent=1.0, model_factory=partial(Shared, aligned=False)),
    "sharedBoth": dict(
        kind="pool", rank_weight=0.2, exponent=1.0, model_factory=Shared, occurrence_weight=0.5, direction_weight=0.35
    ),
}

if __name__ == "__main__":
    main(RECIPES, "shared", STAGES, pair_inputs)
