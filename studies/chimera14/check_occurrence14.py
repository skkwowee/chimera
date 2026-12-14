"""Compare conditional logits to explicit probability normalization and check gradient masks."""

import torch
from joint14 import occurrence_loss

torch.manual_seed(14)
z = torch.randn(7, 6, requires_grad=True)
y = torch.tensor([0, 1, 2, 3, 4, -1, 1])
mask = (y >= 0) & (y < 3)
p = z[:, 1:4].softmax(1)
truth = torch.where(y == 1, p[:, 1], p[:, 0] + p[:, 2])
actual = occurrence_loss(z, y)
torch.testing.assert_close(actual, -truth[mask].log().mean())
actual.backward()
assert not z.grad[~mask].count_nonzero() and not z.grad[:, [0, 4, 5]].count_nonzero()
assert z.grad[mask, 1:4].abs().sum() > 0
assert occurrence_loss(z[~mask], y[~mask]) == 0
assert torch.isfinite(occurrence_loss(1e4 * z, y))
print("Conditional normalization, exclusions, empty batches and extreme logits verified")
