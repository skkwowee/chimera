"""Let the winner head use estimated future separation of each player."""

import sys

import torch
from torch import nn
from widejoint15 import Wide, train

MODES = ("moving", "current", "unweighted", "none")


class Pool(Wide):
    def __init__(self, mode):
        super().__init__(mode)
        self.adjust = nn.Sequential(nn.Linear(256, 48), nn.SiLU(), nn.Linear(48, 1, bias=False))

    def select(self, summary):
        return summary

    def readout(self, c, z, valid):
        result = super().readout(c, z, valid)
        player = z.reshape(len(z), 2, 5, 64)
        delta = player - player.mean(2, keepdim=True)
        probs = self.logp.exp()[..., :5]
        # Include the chance of an intact sample. Only use this correction at five versus five.
        summary = self.select(torch.einsum("bhtp,btpd->bhtd", probs, delta)).flatten(1)
        if self.mode == "unweighted":
            summary = summary * 0
        correction = self.adjust(summary).flatten() - self.adjust(torch.zeros_like(summary)).flatten()
        return result + correction * valid.all(1)


if __name__ == "__main__":
    transfer = "--maps" in sys.argv
    if "--score" in sys.argv:
        from checksteady15 import main as score

        score(transfer, False, study=("widepool", MODES))
    else:
        train(transfer, "--test" in sys.argv, MODES, Pool, "widepool")
