"""Shared team scoring with a separate context term for side-specific effects."""

from functools import partial

import torch
from sequence15 import Change
from sides15 import main
from torch import nn


class Difference(Change):
    def __init__(self, *args, mode):
        super().__init__(*args)
        self.mode = mode
        self.bias = nn.Sequential(nn.Linear(55, 32), nn.SiLU(), nn.Linear(32, 1))
        self.player = nn.Sequential(nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 1, bias=False))
        if mode == "player":
            del self.out
        else:
            del self.player

    def readout(self, c, z, valid):
        h = z.reshape(len(c), 2, 5, 64)
        mask = valid.reshape(len(c), 2, 5, 1)
        if self.mode == "player":
            scores = (self.player(h) * mask).sum(2).squeeze(-1)
        else:
            mean = (h * mask).sum(2) / mask.sum(2).clamp_min(1)
            peak = h.masked_fill(~mask, -1e6).amax(2).masked_fill(~mask.any(2), 0)
            teams = torch.cat([mean, peak], -1)
            state = c if self.mode == "context" else torch.zeros_like(c)
            features = torch.cat([state[:, None].expand(-1, 2, -1), teams, teams.flip(1)], -1)
            scores = self.out(features).squeeze(-1)
        return self.bias(c).flatten() + scores[:, 0] - scores[:, 1]


def check():
    torch.manual_seed(15)
    c = torch.randn(4, 55)
    z = torch.randn(4, 10, 64)
    mask = torch.rand(4, 10) > 0.3
    mask[1, :5] = False
    order = [1, 2, 3, 4, 0, 8, 9, 7, 6, 5]
    for mode in ["context", "teams", "player"]:
        model = Difference(76, 55, 17, True, mode=mode).eval()
        a = model.readout(c, z, mask)
        b = model.readout(c, z.roll(5, 1), mask.roll(5, 1))
        torch.testing.assert_close(a + b, 2 * model.bias(c).flatten())
        torch.testing.assert_close(a, model.readout(c, z[:, order], mask[:, order]))
    print("Team score checks passed", flush=True)


if __name__ == "__main__":
    check()
    models = {k: partial(Difference, mode=k) for k in ["context", "teams", "player"]}
    main([(n, k) for n in [17, 1] for k in models], prefix="diff", factories=models)
