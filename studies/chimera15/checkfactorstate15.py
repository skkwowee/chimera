"""Check the player probability decomposition and report fixed development comparisons."""

import sys

import torch
from checkonset15 import main as players
from checktiming15 import main as team
from factorstate15 import MODES, Factored, check
from jointgain15 import main as joint
from scene15 import Scene, loss


def verify():
    check()
    x = torch.randn(6, 17, 10, 76)
    c = torch.randn(6, 55)
    live = torch.rand(6, 10) > 0.25
    live[:, 0] = True
    labels = torch.randint(0, 5, (6, 10)).masked_fill(~live, -1)
    y = torch.arange(6) % 3
    control = Scene("partial").eval()
    for mode in MODES:
        model = Factored(mode).eval()
        model.load_state_dict(control.state_dict())
        out = model(c, x, live)
        torch.testing.assert_close(out[0].sum(-1), torch.ones(6))
        if mode == "stop":
            torch.testing.assert_close(out, control(c, x, live))
        loss(out, y, labels, "marginal").mean().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


if __name__ == "__main__":
    verify()
    if "--test" not in sys.argv:
        team("factorstate")
        players("factorstate", MODES)
        joint("factorstate")
