"""Teach the selected scene model how long each count difference persists."""

import numpy as np
import torch
from equal15 import extra
from fineplayer15 import FRESH, SEEDS
from scene15 import Scene, main
from torch import nn

MODES = ("duration", "matched", "timing", "permuted", "both")
RUNS = (*SEEDS, *FRESH)


class Duration(Scene):
    def __init__(self, mode):
        super().__init__(mode)
        self.when = nn.Linear(64, 10)
        self.occupancy = nn.Linear(128, 3)

    def readout(self, c, z, valid):
        out = super().readout(c, z, valid)
        mask = valid.reshape(-1, 2, 5, 1)
        pooled = (z.reshape(-1, 2, 5, 64) * mask).sum(2) / mask.sum(2).clamp_min(1)
        self.duration_logits = self.occupancy(pooled.flatten(1))
        self.time_logits = self.when(z)
        return out


def labels(h, idx):
    linked = idx >= 0
    active = h[:, -1, :, 5] > 0
    present = h[idx.clip(min=0), 7:17, :, 5] > 0
    lost = active[:, None, :] & ~present & linked[:, None, None]
    assert not (lost[:, :-1] & ~lost[:, 1:]).any()
    gap = lost[:, :, 5:].sum(2) - lost[:, :, :5].sum(2)
    occupancy = np.eye(3)[np.sign(gap) + 1].mean(1)
    first = np.where(lost.any(1), lost.argmax(1), -1)
    np.testing.assert_allclose(occupancy.sum(1), 1)
    np.testing.assert_array_equal(first >= 0, lost[:, -1])
    return occupancy, first, linked, np.sign(gap[:, -1]) + 1


def rotate(x, groups, n):
    # Restrict the cyclic shift to the current training batch and endpoint class.
    out = x.clone()
    for i in range(n):
        mask = groups == i
        out[mask] = x[mask].roll(1, 0)
    return out


def run():
    saved = {}

    def views(d, h, r, idx, inputs, t, states, mode):
        occ, first, linked, end = labels(h, idx)
        np.testing.assert_array_equal(end[linked], t.cpu().numpy()[linked])
        np.testing.assert_array_equal(first >= 0, states.cpu().numpy() == 0)
        saved["labels"] = (
            torch.as_tensor(occ, dtype=torch.float32, device=t.device),
            torch.as_tensor(first, device=t.device),
            torch.as_tensor(linked, device=t.device),
        )
        return inputs, t, states, None

    def objective(inputs, h, r, mode):
        partial = extra(inputs, h, r, "partial")
        occ, first, known = saved["labels"]

        def apply(model, batch, cost, t, states, outputs):
            cost = partial(model, batch, cost, t, states, outputs)
            if mode in ("duration", "matched", "both"):
                target = occ[batch]
                if mode == "matched":
                    target = rotate(target, torch.where(known[batch], t[batch], -1), 3)
                cost = cost - 0.25 * (target * model.duration_logits.log_softmax(-1)).sum(-1) * known[batch]
            if mode in ("timing", "permuted", "both"):
                times = first[batch]
                if mode == "permuted":
                    times = rotate(times, (times >= 0).long() - 1, 1)
                logp = model.time_logits.log_softmax(-1).gather(-1, times.clamp_min(0).unsqueeze(-1)).squeeze(-1)
                cost = cost - 0.1 * (logp * (times >= 0)).sum(-1) / (times >= 0).sum(-1).clamp_min(1)
            return cost

        return apply

    main("duration", MODES, RUNS, extra=objective, training_views=views, factory=Duration)


if __name__ == "__main__":
    run()
