"""Ensure player permutations reindex both sides of the route tensor."""

import torch
from pairnet14 import PairNet

torch.manual_seed(14)
x = torch.randn(4, 5, 10, 81)
x[..., 76:] = x[..., 76:].abs()
alive = torch.rand(4, 10) > 0.4
alive[:, [0, 5]] = True
c = torch.randn(4, 55)
left, right = torch.randperm(5), torch.randperm(5)
order = torch.cat([left, 5 + right])
alt = x[:, :, order].clone()
alt[:, :, :5, 76:] = alt[:, :, :5, 76:][..., right]
alt[:, :, 5:, 76:] = alt[:, :, 5:, 76:][..., left]
for current in [False, True]:
    model = PairNet("pool", 81, 55, current=current).eval()
    output, actions = model(c, x, alive)
    result, players = model(c, alt, alive[:, order])
    torch.testing.assert_close(output, result, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(actions[:, order], players, atol=1e-5, rtol=1e-5)
    z = x.clone()
    z[:, 0, :, 76:] = 0
    before = model.messages(x, alive)
    assert torch.equal(before, model.messages(z, alive)) == current
    z = x.masked_fill(~alive[:, None, :, None], 20)
    torch.testing.assert_close(before, model.messages(z, alive))
    output.sum().backward()
    assert model.partner[0].weight.grad.abs().sum() > 0
print("Pair reindexing, unavailable players, temporal control and gradient checks passed")
