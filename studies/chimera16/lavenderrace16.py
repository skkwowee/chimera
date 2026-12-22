"""Lavender. Predict each player's actions around the first defuse.

Keep the two-second tasks from Attempts. Add five player labels
at defuse time for all live players, using the targets only in
the loss. Race vs Condition is the main comparison on the 151-way
summed Brier at held postplant gun kills. Swap rotates only the
additional training targets among living teammates, preserving
team totals. Other variants change features for Race as in Kalmia.
"""

import torch
from lavenderbank16 import labels
from lavendernet16 import OUT, Attempts, run
from torch.nn import functional as F

MAIN = ("race", "swap")
TEST = ("peer", "old", "quiet", "team", "still", "wrong", "solo")


def path(s, key):
    return OUT / f"lavenderrace-{s}-{key}-local.npz"


class Race(Attempts):
    width = 10

    def loss(self, out, y, actor, hit, live, op):
        joint, aux, value = out
        base = super().loss((joint, aux[..., :5], value), y, actor[..., :5], hit, live, op)
        targets = actor[..., 5:].float()
        if self.key == "swap":
            # Permute the live slots cyclically and leave singletons unchanged.
            group = live.unflatten(2, (2, 5))
            slot = torch.arange(5, device=live.device)
            delta = (slot[None] - slot[:, None] - 1) % 5
            ix = delta.masked_fill(~group[..., None, :], 6).argmin(-1)
            targets = targets.unflatten(2, (2, 5)).gather(3, ix[..., None].expand(-1, -1, -1, -1, 5)).flatten(2, 3)
        loss = F.binary_cross_entropy_with_logits(aux[..., 5:] - 1.5, targets, reduction="none")
        return base + 0.11 * (loss.sum(3) * live).sum(2).mean(1).sum()


if __name__ == "__main__":
    run(MAIN, TEST, path, Race, auxiliary=labels)
