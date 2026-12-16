"""Factor the next roster change into occurrence, side and identity in a joint model."""

import sys

import torch
from firstout15 import MODES, train
from pairflow15 import Messages
from torch import nn


class Split(Messages):
    def __init__(self, mode):
        super().__init__(mode)
        self.player = nn.Sequential(nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 1))
        self.scene = nn.Sequential(nn.Linear(311, 64), nn.LayerNorm(64), nn.SiLU(), nn.Linear(64, 3))

    def readout(self, c, z, valid):
        mask = valid.reshape(-1, 2, 5, 1)
        per = z.reshape(-1, 2, 5, 64)
        mean = (per * mask).sum(2) / mask.sum(2).clamp_min(1)
        peak = per.masked_fill(~mask, -1e5).amax(2).masked_fill(~mask.any(2), 0)
        scene = self.scene(torch.cat([c, mean.flatten(1), peak.flatten(1)], 1))
        scene[:, :2] = scene[:, :2].masked_fill(~mask.any(2).squeeze(-1), -1e5)
        slots = self.player(per).squeeze(-1).masked_fill(~mask.squeeze(-1), -1e5)
        joint = scene[:, :2, None] + slots.log_softmax(-1)
        self.logits = torch.cat([joint.flatten(1), scene[:, 2:]], 1)
        return super().readout(c, z, valid)


if __name__ == "__main__":
    transfer = "--maps" in sys.argv
    if "--score" in sys.argv:
        from checksteady15 import main

        main(transfer, False, study=("firstsplit", MODES))
    else:
        train(transfer, "--test" in sys.argv, Split, "firstsplit")
