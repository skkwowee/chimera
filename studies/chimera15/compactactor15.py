"""Limit the actor adjustment to 108 parameters shared across scenes and time."""

import torch
from actor15 import Actor, run
from torch import nn


def geometry(x):
    now = x[:, -1]
    xyz = now[..., :3] * x.new_tensor([2, 2, 0.6])
    delta = xyz[:, :, None] - xyz[:, None, :]
    distance = delta.norm(dim=-1)
    i = torch.arange(10, device=x.device)
    same = i[:, None] // 5 == i[None, :] // 5
    values = []
    for mask in [same & (i[:, None] != i[None, :]), ~same]:
        values.append(distance.masked_fill(~mask, 1e4).amin(-1).clamp_max(2))
        values.append((distance.clamp_max(2) * mask).sum(-1) / mask.sum(-1))
    values.extend([(xyz[..., 2] - xyz[..., 2].mean(1, keepdim=True)).clamp(-1, 1), now[..., 6]])
    return torch.stack(values, -1)


class Compact(Actor):
    def __init__(self, mode):
        super().__init__(mode)
        del self.effect
        self.table = nn.Parameter(torch.zeros(6, 18))

    def forward(self, c, x, alive):
        self.context = geometry(x)
        return super().forward(c, x, alive)

    def coefficients(self, z):
        # Share six coefficients across four steps and four latent scenes.
        part = (self.context @ self.table).tanh().reshape(-1, 2, 5, 3, 1, 1, 6)
        return part.expand(-1, -1, -1, -1, 4, 4, -1).flatten(-2) / 4


def check():
    torch.manual_seed(39)
    x = torch.randn(5, 17, 10, 76)
    v = torch.ones(5, 10, dtype=torch.bool)
    c = torch.randn(5, 55)
    v[0, 3] = False
    model = Compact("aligned").eval()
    base = model(c, x, v)[0]
    base[:, 1].sum().backward()
    assert torch.isfinite(model.table.grad).all() and model.table.grad.abs().sum() > 0
    with torch.no_grad():
        model.table.normal_()
        actual = model(c, x, v)[0]
        torch.testing.assert_close(base[0], actual[0])
        assert not torch.allclose(base[1:], actual[1:])
        order = [3, 4, 2, 0, 1, 9, 8, 7, 5, 6]
        torch.testing.assert_close(actual, model(c, x[:, :, order], v[:, order])[0])
        shifted = x.clone()
        shifted[..., :3] += 0.5
        torch.testing.assert_close(geometry(x), geometry(shifted))
    print("Compact actor checks passed", flush=True)


if __name__ == "__main__":
    check()
    run("compactactor", Compact, batch_size=512)
