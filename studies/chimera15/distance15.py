"""Refine movement supervision with conditional five-second 3D displacement bins."""

import numpy as np
import torch
from equal15 import extra
from scene15 import Scene, main
from torch import nn
from transitions15 import targets

MODES = ("residual", "allmoving", "shared")


class Distance(Scene):
    def __init__(self, mode):
        super().__init__(mode)
        self.distance = nn.Sequential(nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 12))

    def readout(self, c, z, valid):
        if self.training:
            self.bins = self.distance(z).reshape(-1, 10, 4, 3).log_softmax(-1)
        return super().readout(c, z, valid)


def setup():
    from features14 import development

    d, h, r, _ = development()
    labels, idx = targets(d, h, r)
    i = np.flatnonzero(idx >= 0)
    dist = np.linalg.norm(h[idx[i], -1, :, :3] - h[i, -1, :, :3], axis=-1)
    np.testing.assert_array_equal(labels[i, :, 1] >= 2, (dist >= 100) & (labels[i, :, 1] > 0))
    bins = np.zeros((len(d), 10), dtype=np.int64)
    bins[i] = np.digitize(dist, [300, 600])
    target = torch.tensor(bins, device="cuda")

    def objective(inputs, h, r, mode):
        base = extra(inputs, h, r, "partial")

        def apply(model, batch, cost, t, states, outputs):
            value = base(model, batch, cost, t, states, outputs)
            current = states[batch]
            known = current == 4 if mode == "residual" else current >= 2
            index = (current - 1).clamp(0, 3) if mode != "shared" else torch.zeros_like(current)
            logits = model.bins.gather(2, index[:, :, None, None].expand(-1, -1, 1, 3)).squeeze(2)
            logp = logits.gather(2, target[batch, :, None]).squeeze(-1)
            return value - 0.25 * (logp * known).sum(1) / known.sum(1).clamp_min(1)

        return apply

    return objective


if __name__ == "__main__":
    main("distance", MODES, extra=setup(), factory=Distance, save_players=True)
