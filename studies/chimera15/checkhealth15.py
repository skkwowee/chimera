"""Check training-only health supervision and audit unmodified development times."""

import sys

import torch
from checkonset15 import main as players
from checktiming15 import main as team
from health15 import MODES, Health


def check():
    torch.manual_seed(15)
    model = Health("survivorhp")
    inputs = torch.randn(4, 55), torch.randn(4, 17, 10, 76), torch.ones(4, 10, dtype=torch.bool)
    model(*inputs)
    assert model.future.shape == (4, 10)
    model.future.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.head.parameters())
    model.eval()
    with torch.no_grad():
        expected = model(*inputs)[0]
        for p in model.head.parameters():
            p.fill_(torch.nan)
        torch.testing.assert_close(model(*inputs)[0], expected)
    print("Training-only head verified")


if __name__ == "__main__":
    check()
    if "--test" not in sys.argv:
        team("health")
        players("health", MODES)
