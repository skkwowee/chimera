"""Pool all ten evolving player states before modeling the two teams together."""

import sys

import torch
from relative16 import rank
from social16 import main
from torch import nn
from wave16 import Network as Wave
from wave16 import check
from wave16 import pack as pack

PROFILE = "collective"
MODES = ("person", "peer", "cue", "centered", "current", "winner")


def cue_only(x):
    # Keep flag onset and age, removing the response, first mover and ordering.
    cues = x[..., 29:].unflatten(-1, (4, 5))
    return torch.cat([x[..., :29], torch.cat([cues[..., :2], cues[..., 2:] * 0], -1).flatten(-2)], -1)


class Network(Wave):
    def __init__(self, n, width, mode):
        super().__init__(n, width, mode)
        self.group = nn.GRU(48, 24, batch_first=True)
        self.readout = nn.Linear(24, 1, bias=False)

    def encode(self, c, z, x):
        n = len(c)
        if self.mode == "cue":
            x = cue_only(x)
        seq = self.encoder(x.reshape(n * 10, 10, 49))[0].reshape(n, 2, 5, 10, 24)
        mem = seq[:, :, :, -1].reshape(n, 10, 24)
        scene = self.context(c)
        side = torch.arange(10, device=z.device).ge(5).float().view(1, 10, 1).expand(n, 10, 1)
        role = self.role(torch.cat([z, rank(z), side, scene[:, None].expand(-1, 10, -1)], 2))
        aux = self.aux(torch.cat([role, mem], 2))
        live = z[:, :, -1:].reshape(n, 2, 5, 1)

        def center(t):
            v = t.reshape(n, 2, 5, 24)
            return (v - (v * live).sum(2, keepdim=True) / live.sum(2, keepdim=True).clamp_min(1)) * live

        terms = (center(mem) * center(role)).sum((1, 2, 3)) / 24**0.5
        # Keep departed players' histories. No end-of-window mask enters this sequence.
        pooled = seq.mean(2).transpose(1, 2).flatten(2)
        residual = self.readout(self.group(pooled)[1][0]).flatten()
        if self.mode == "centered":
            residual = residual * 0
        return self.base(scene).flatten() + terms + residual, aux


if __name__ == "__main__":
    if "--test" in sys.argv:
        check()
        x = torch.ones(1, 10, 10, 49)
        y = cue_only(x)
        assert torch.equal(y[..., :29], x[..., :29])
        v = y[..., 29:].unflatten(-1, (4, 5))
        assert v[..., :2].all() and not v[..., 2:].any()
    main("--test" in sys.argv, "--maps" in sys.argv, variant=sys.modules[__name__])
