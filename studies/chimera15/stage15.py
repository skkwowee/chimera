"""Share player histories and adjust output logits by the current roster."""

from functools import partial

import torch
from sequence15 import Change, run
from torch import nn

MODES = ("shared", "opening", "survivors", "balance", "joint")


class Stage(Change):
    def __init__(self, *args, mode):
        super().__init__(*args)
        self.mode = mode
        self.last = self.out[-1]
        self.out = self.out[:-1]
        self.adjust = nn.Parameter(torch.zeros(6, 97))

    def readout(self, c, z, valid):
        hidden = super().readout(c, z, valid).reshape(len(c), 96)
        counts = valid.reshape(-1, 2, 5).sum(2)
        total = counts.sum(1)
        opening = (total == 10).long()
        stage = (total >= 5).long() + (total >= 8).long()
        equal = (counts[:, 0] == counts[:, 1]).long()
        idx = {
            "shared": opening * 0,
            "opening": opening,
            "survivors": stage,
            "balance": equal,
            "joint": stage * 2 + equal,
        }[self.mode]
        correction = nn.functional.linear(hidden, self.adjust[:, :96], self.adjust[:, 96]).gather(1, idx[:, None])
        return (self.last(hidden) + correction * (self.mode != "shared")).flatten()


if __name__ == "__main__":
    run(
        [(17, True, 1, m) for m in MODES],
        seeds=(315, 415, 515),
        prefix="stage",
        table="stage",
        factories={m: partial(Stage, mode=m) for m in MODES},
    )
