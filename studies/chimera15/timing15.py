"""Factor five-second inactivity into early and late transitions within each scene."""

import torch
from counts15 import outcomes
from equal15 import extra
from scene15 import Scene, main
from torch import nn
from transitions15 import targets

MODES = ("randomtime", "timing", "teamtime", "both")


class Timing(Scene):
    def __init__(self, mode):
        super().__init__(mode)
        self.split = nn.Linear(64, 4)

    def readout(self, c, z, valid):
        if self.training:
            self.early = self.split(z).transpose(1, 2).sigmoid()
        return super().readout(c, z, valid)


def penalties(outputs, live, fraction, late, early):
    _, prior, logp = outputs
    lost = logp[..., 0].exp() * live[:, None, :].bool()
    first = lost * fraction
    mass = prior.exp()[:, :, None]
    rate = (mass * first).sum(1) / (mass * lost).sum(1).clamp_min(1e-10)
    lp = torch.where(early, rate, 1 - rate).clamp_min(1e-8).log()
    individual = -(lp * late.eq(0)).sum(1) / late.ge(0).sum(1).clamp_min(1)
    q = (mass * outcomes(first)).sum(1)
    count = early.long().reshape(-1, 2, 5).sum(2)
    label = 1 + (count[:, 1] - count[:, 0]).sign()
    team = -q.gather(1, label[:, None]).flatten().clamp_min(1e-8).log() * late.ge(0).any(1)
    return individual, team


def setup():
    from features14 import development

    d, h, r, _ = development()
    states, _ = targets(d, h, r)
    first = states[:, :, 0] == 0
    late = states[:, :, 1] == 0
    assert not (first & ~late).any()
    early = torch.tensor(first, device="cuda")

    def objective(inputs, h, r, mode):
        base = extra(inputs, h, r, "partial")

        def apply(model, batch, cost, t, labels, outputs):
            value = base(model, batch, cost, t, labels, outputs)
            target = early[batch]
            if mode == "randomtime":
                # Shuffle only the training batch's labels among eligible player slots.
                mask = labels[batch] == 0
                target = target.clone()
                target[mask] = target[mask].roll(1)
            individual, team = penalties(outputs, inputs[2][batch], model.early, labels[batch], target)
            if mode != "teamtime":
                value = value + 0.5 * individual
            if mode in ("teamtime", "both"):
                value = value + 0.25 * team
            return value

        return apply

    return objective


def check():
    torch.manual_seed(123)
    prior = torch.randn(5, 4).log_softmax(1)
    logits = torch.randn(5, 4, 10, 5, requires_grad=True)
    z = torch.randn(5, 4, 10, requires_grad=True)
    labels = torch.randint(0, 4, (5, 10))
    labels[0] = -1
    early = (labels == 0) & (torch.rand(5, 10) < 0.4)

    def compute(k):
        t = labels.roll(k, 1)
        return penalties(
            (None, prior, logits.log_softmax(-1).roll(k, 2)), t >= 0, z.sigmoid().roll(k, 2), t, early.roll(k, 1)
        )

    a, b = compute(0)
    torch.testing.assert_close((a, b), compute(5))
    assert a[0] == b[0] == 0
    (a + b).sum().backward()
    assert torch.isfinite(logits.grad).all() and torch.isfinite(z.grad).all()


if __name__ == "__main__":
    check()
    main("timing", MODES, extra=setup(), factory=Timing, save_players=True)
