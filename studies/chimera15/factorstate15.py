"""Separate player activity odds from the relative scores of the four movements."""

import math

import torch
from counts15 import outcomes
from fineplayer15 import objective
from scene15 import Scene, main
from sequence15 import Change
from torch.nn import functional as F

MODES = ("binary", "mean", "stop", "halfway")


def factor(raw, mode):
    other = raw[..., 1:]
    full = other.logsumexp(-1)
    center = other.mean(-1) + math.log(4)
    if mode == "binary":
        live = math.log(4)
    elif mode == "mean":
        live = center
    elif mode == "stop":
        live = center + (full - center).detach()
    elif mode == "halfway":
        live = (full + center) / 2
    else:
        raise ValueError(mode)
    odds = raw[..., 0] - live
    return torch.cat([F.logsigmoid(odds)[..., None], F.logsigmoid(-odds)[..., None] + other.log_softmax(-1)], -1)


class Factored(Scene):
    def readout(self, c, z, valid):
        prior = Change.readout(self, c, z, valid).view(-1, 4).log_softmax(1)
        raw = self.states(z).reshape(-1, 10, 4, 5).transpose(1, 2)
        logp = factor(raw, self.mode)
        inactive = logp[..., 0].exp() * valid[:, None, :]
        return (prior.exp().unsqueeze(-1) * outcomes(inactive)).sum(1), prior, logp


def check():
    torch.manual_seed(15)
    x = torch.randn(6, 4, 10, 5, requires_grad=True)
    shifted = x.detach().clone()
    shifted[..., 1] += 2
    shifted[..., 2] -= 2
    for mode in MODES:
        p = factor(x, mode)
        torch.testing.assert_close(p.exp().sum(-1), torch.ones_like(x[..., 0]))
        torch.testing.assert_close(p[..., 1:].softmax(-1), x[..., 1:].softmax(-1))
        if mode == "stop":
            torch.testing.assert_close(p, x.log_softmax(-1))
        if mode in ("mean", "binary"):
            torch.testing.assert_close(p[..., 0], factor(shifted, mode)[..., 0])
        grad = torch.autograd.grad(p[..., 0].sum(), x)[0]
        assert torch.isfinite(grad).all()
        if mode != "halfway":
            torch.testing.assert_close(grad[..., 1], grad[..., 2])
    print("Factor checks passed", flush=True)


if __name__ == "__main__":
    check()
    main("factorstate", MODES, extra=objective, factory=Factored, save_players=True)
