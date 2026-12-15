"""Predict a distribution of first inactivity times across five one-second bins."""

import numpy as np
import torch
from counts15 import outcomes
from equal15 import extra
from scene15 import Scene, main
from torch import nn
from transitions15 import targets

MODES = ("interval", "prefix", "combined")


class Interval(Scene):
    def __init__(self, mode):
        super().__init__(mode)
        self.duration = nn.Linear(64, 20)

    def readout(self, c, z, valid):
        if self.training:
            self.steps = self.duration(z).reshape(-1, 10, 4, 5).transpose(1, 2).softmax(-1)
        return super().readout(c, z, valid)


def losses(outputs, steps, active, observed, known):
    _, prior, logp = outputs
    mass = prior.exp()[:, :, None]
    lost = logp[..., 0].exp() * active[:, None, :].bool()
    conditional = (mass[..., None] * lost[..., None] * steps).sum(1) / (mass * lost).sum(1).clamp_min(1e-9)[..., None]
    first = observed.long().diff(dim=-1, prepend=torch.zeros_like(observed[..., :1], dtype=torch.long))
    individual = -(conditional.clamp_min(1e-9).log() * first).sum((1, 2)) / known.sum(1).clamp_min(1)
    cumulative = steps.cumsum(-1)[..., :4].transpose(-1, -2) * lost[:, :, None, :]
    pred = (outcomes(cumulative) * mass[..., None]).sum(1)
    count = observed.long().reshape(-1, 2, 5, 5).sum(2)
    target = 1 + (count[:, 1, :4] - count[:, 0, :4]).sign()
    team = -pred.gather(-1, target[:, :, None]).clamp_min(1e-8).log().mean((1, 2)) * known.any(1)
    return individual, team


def setup():
    from features14 import development

    d, h, r, _ = development()
    states, idx = targets(d, h, r)
    valid = idx >= 0
    observed = np.zeros((len(d), 10, 5), dtype=bool)
    for sec in range(1, 6):
        observed[valid, :, sec - 1] = (h[valid, -1, :, 5] > 0) & (h[idx[valid], 6 + 2 * sec, :, 5] <= 0)
    assert (np.diff(observed.astype(int), axis=-1) >= 0).all()
    np.testing.assert_array_equal(observed[:, :, [1, 4]], states == 0)
    times = torch.tensor(observed, device="cuda")

    def objective(inputs, h, r, mode):
        base = extra(inputs, h, r, "partial")

        def apply(model, batch, cost, t, labels, outputs):
            value = base(model, batch, cost, t, labels, outputs)
            i, q = losses(outputs, model.steps, inputs[2][batch], times[batch], labels[batch] >= 0)
            if mode != "prefix":
                value = value + 0.5 * i
            if mode != "interval":
                value = value + 0.25 * q
            return value

        return apply

    return objective


def check():
    torch.manual_seed(15)
    raw = torch.randn(6, 4, 10, 5, requires_grad=True)
    p = torch.randn_like(raw, requires_grad=True)
    prior = torch.randn(6, 4).log_softmax(1)
    active = torch.rand(6, 10) > 0.3
    active[0] = False
    time = torch.randint(1, 7, (6, 10))
    observed = active[..., None] & (time[..., None] <= torch.arange(1, 6))

    def score(k):
        live = active.roll(k, 1)
        return losses(
            (None, prior, p.log_softmax(-1).roll(k, 2)), raw.softmax(-1).roll(k, 2), live, observed.roll(k, 1), live
        )

    a, b = score(0)
    torch.testing.assert_close((a, b), score(5))
    assert a[0] == b[0] == 0
    (a + b).sum().backward()
    assert torch.isfinite(p.grad).all() and torch.isfinite(raw.grad).all()


if __name__ == "__main__":
    check()
    main("interval", MODES, extra=setup(), factory=Interval, save_players=True)
