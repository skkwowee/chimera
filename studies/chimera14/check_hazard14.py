"""Validate temporal monotonicity, conditional normalization and gradients."""

import torch
from hazard14 import combine, cumulative

torch.manual_seed(14)
z = torch.randn(12, 10, 6, requires_grad=True)
risk = cumulative(z)
assert (risk.diff(dim=-1) >= 0).all()
assert torch.isfinite(cumulative(z * 1000)).all()
logits = torch.randn(12, 6)
p = risk[..., -1].sigmoid()
orig = logits[:, 1:].softmax(1)
for mode in ("separate", "direction", "full"):
    pred = combine(logits, p, mode)[:, 1:].softmax(1)
    torch.testing.assert_close(pred[:, 3:], orig[:, 3:])
    if mode != "full":
        torch.testing.assert_close(pred[:, 1], orig[:, 1])
torch.testing.assert_close(combine(logits, p * 0, "direction"), logits, atol=1e-6, rtol=1e-6)
pred[:, 0].sum().backward()
assert (z.grad.abs().sum((0, 1)) > 0).all()
print("Temporal order, preserved probabilities, zero swing case and gradients passed")
