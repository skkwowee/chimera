"""Check correspondence, masking and permutation symmetry of shared opponent inputs."""

import torch
from shared14 import Shared

torch.manual_seed(14)
valid = torch.ones(2, 2, 5, dtype=torch.bool)
valid[1, :, 1:] = False
mask = valid.flip(1)[:, :, None, :, None]
e = torch.randn(2, 2, 5, 5, 12)
order = torch.tensor([3, 1, 2, 0, 4])
for linked in [False, True]:
    model = Shared("pool", 81, 55, aligned=linked)
    z = model.partner_context(e, valid, mask)
    assert not z[1, :, 0].count_nonzero()
    if linked:
        torch.testing.assert_close(z[0, 0, 0], e[0, 0, 1:].mean(0))
    else:
        torch.testing.assert_close(z[0, 0, 0, 0], e[0, 0, 1:].mean((0, 1)))
    out = model.aggregate(e, valid, mask)
    torch.testing.assert_close(out, model.aggregate(e[:, :, :, order], valid, mask[:, :, :, order]))
    x = e.clone()
    x[1, :, 1:] += 10
    x[1, :, :, 1:] += 10
    torch.testing.assert_close(out, model.aggregate(x, valid, mask))
    logits, actions = model(torch.randn(2, 55), torch.randn(2, 5, 10, 81), valid.flatten(1))
    assert torch.isfinite(logits).all() and torch.isfinite(actions).all()
    out.sum().backward()
    assert all(m.weight.grad.abs().sum() > 0 for m in [model.update[0], model.score])
print("Shared opponent and pooled controls passed")
