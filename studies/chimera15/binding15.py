"""Route forecast action probabilities into each player's representation before pooling."""

from functools import partial

import torch
from actions15 import Actions, main
from torch import nn

MODES = {
    "off": ("off", 0.25),
    "latent": ("direct", 0),
    "direct": ("direct", 0.25),
    "detach": ("detach", 0.25),
    "team": ("team", 0.25),
    "equal": ("direct", 1),
}


class Binding(Actions):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.project = nn.Linear(5, 64, bias=False)

    def readout(self, c, z, valid):
        aux = self.action(z)
        p = aux.sigmoid() - 0.5
        if self.mode == "detach":
            p = p.detach()
        if self.mode == "team":
            v = valid.view(-1, 2, 5, 1)
            avg = (p.view(-1, 2, 5, 5) * v).sum(2, keepdim=True) / v.sum(2, keepdim=True).clamp_min(1)
            p = avg.expand(-1, -1, 5, -1).reshape_as(p)
        if self.mode != "off":
            z = z + self.project(p)
        return self.outcome(c, z, valid), aux

    def outcome(self, c, z, valid):
        from sequence15 import Change

        return Change.readout(self, c, z, valid)


def check():
    torch.manual_seed(15)
    c = torch.randn(3, 55)
    z = torch.randn(3, 10, 64)
    valid = torch.ones(3, 10, dtype=torch.bool)
    valid[1, :5] = False
    order = [1, 3, 4, 0, 2, 7, 6, 9, 8, 5]
    for mode, _ in MODES.values():
        model = Binding(mode).eval()
        y, aux = model.readout(c, z, valid)
        other, a = model.readout(c, z[:, order], valid[:, order])
        torch.testing.assert_close(y, other)
        torch.testing.assert_close(aux[:, order], a)
        grad = torch.autograd.grad(y.sum(), aux, allow_unused=True)[0]
        assert (grad is None) == (mode in ["off", "detach"])
        if grad is not None:
            assert not grad[~valid].any() and grad[valid].abs().sum() > 0
    print("Binding gradient and permutation checks passed", flush=True)


if __name__ == "__main__":
    check()
    main(
        {k: (scale, 0, 5) for k, (_, scale) in MODES.items()},
        prefix="binding",
        factories={k: partial(Binding, mode) for k, (mode, _) in MODES.items()},
    )
