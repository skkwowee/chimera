"""Check explicit pair averages, then compare movement and advantage across all five variants."""

import sys

import torch
from checkonset15 import main as players
from checktiming15 import main as team
from jointgain15 import main as joint
from movecontext15 import MODES, Context, check


def verify():
    check()
    model = Context("context")
    with torch.no_grad():
        model.table.normal_()
    p = torch.randn(1, 4, 10, 4).softmax(-1)
    valid = torch.tensor([[True, True, False, True, False, True, False, True, True, True]])
    out = model.adjust(p, valid)
    for i in range(10):
        total = 0
        for k in range(2):
            neighbors = [j for j in range(10) if valid[0, j] and i != j and int(i // 5 != j // 5) == k]
            total += sum((p[0, :, i] @ model.table[k] * p[0, :, j]).sum(-1) for j in neighbors) / len(neighbors)
        torch.testing.assert_close(out[0, :, i], total)
    out.sum().backward()
    assert torch.isfinite(model.table.grad).all() and (model.table.grad > 0).all()


if __name__ == "__main__":
    verify()
    if "--test" not in sys.argv:
        team("movecontext")
        players("movecontext", MODES)
        joint("movecontext")
