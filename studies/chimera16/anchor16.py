"""Learn residual win logits around a fixed numerical advantage prior."""

import sys

import numpy as np
import torch
from relative16 import Network as Relative
from social16 import main
from timing16 import pack as timing

PROFILE = "anchor"
MODES = ("person", "peer", "plain", "state", "current", "winner")


def pack(h, r):
    counts = (h[:, :, :, 5] > 0).reshape(len(h), 17, 2, 5).sum(-1)
    lead = counts[:, :, 0] - counts[:, :, 1]
    last = lead[:, -1]
    changed = lead[:, ::-1] != last[:, None]
    lag = changed.argmax(1)
    old = lead[np.arange(len(h)), 16 - lag]
    fields = np.column_stack(
        [last, h[:, -1, 0, 13], np.sign(old - last), lag / 16, (lead.mean(1) - last), counts[:, 0] - counts[:, -1]]
    )
    return np.concatenate([timing(h, r), np.broadcast_to(fields[:, None, :], (len(h), 10, 7))], axis=2).astype(
        np.float32
    )


class Network(Relative):
    def __init__(self, n, width, mode):
        super().__init__(n + 7, width, mode)

    def forward(self, c, z, a, idx, peer):
        extra = a[idx[:, -1], 0, -7:]
        if self.mode == "current":
            extra = torch.cat([extra[:, :2], torch.zeros_like(extra[:, 2:])], 1)
        s, aux = super().forward(torch.cat([c, extra], 1), z, a, idx, peer)
        prior = extra[:, 0] + extra[:, 1]
        if self.mode == "plain":
            prior = prior * 0
        return s + prior, aux


if __name__ == "__main__":
    main("--test" in sys.argv, "--maps" in sys.argv, variant=sys.modules[__name__])
