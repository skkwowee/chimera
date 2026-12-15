"""Training-only supervision from changes in health among players still active at five seconds."""

import numpy as np
import torch
from equal15 import extra
from scene15 import Scene, main
from torch import nn
from torch.nn import functional as F
from transitions15 import targets

MODES = ("permutedhp", "survivorhp", "earlyhp")


class Health(Scene):
    def __init__(self, mode):
        super().__init__(mode)
        self.head = nn.Sequential(nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 1))

    def readout(self, c, z, valid):
        if self.training:
            self.future = self.head(z).squeeze(-1)
        return super().readout(c, z, valid)


def labels(d, h, r):
    a, idx = targets(d, h, r)
    i = np.flatnonzero(idx >= 0)
    hp = h[idx[i], 6:17, :, 5]
    surviving = hp[:, -1] > 0
    np.testing.assert_array_equal(surviving, a[i, :, 1] > 0)

    def target(step):
        result = np.full((len(d), 10), -1, dtype=np.int64)
        result[i] = np.where(surviving, hp[:, step] < hp[:, 0], -1)
        return result

    full = target(10)
    early = target(4)
    shuffled = full.copy()
    rng = np.random.default_rng(1515)
    for team in shuffled.reshape(-1, 5):
        mask = team >= 0
        team[mask] = rng.permutation(team[mask])
    np.testing.assert_array_equal(shuffled >= 0, full >= 0)
    np.testing.assert_array_equal(shuffled.reshape(-1, 5).sum(1), full.reshape(-1, 5).sum(1))
    print(
        "eligible, changed by 2s, changed by 5s, reassigned",
        (full >= 0).sum(),
        (early == 1).sum(),
        (full == 1).sum(),
        (shuffled != full).sum(),
        flush=True,
    )
    return dict(permutedhp=shuffled, survivorhp=full, earlyhp=early)


def setup():
    from features14 import development

    data = labels(*development()[:3])

    def objective(inputs, h, r, mode):
        base = extra(inputs, h, r, "partial")
        aux = torch.tensor(data[mode], device=inputs[0].device)

        def apply(model, batch, cost, t, players, outputs):
            y = aux[batch]
            known = y >= 0
            err = F.binary_cross_entropy_with_logits(model.future, y.clamp_min(0).float(), reduction="none")
            return base(model, batch, cost, t, players, outputs) + 0.5 * (err * known).sum(1) / known.sum(1).clamp_min(
                1
            )

        return apply

    return objective


if __name__ == "__main__":
    main("health", MODES, extra=setup(), factory=Health, save_players=True)
