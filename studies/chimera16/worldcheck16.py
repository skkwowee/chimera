"""Check symmetry, per-fold isolation, masked slots and the rollout connection on synthetic data."""

import torch
from worldnet16 import World


def main():
    torch.manual_seed(91)
    dims = (12, 16, 11, 43)
    net = World(2, dims)
    x, h, c = [torch.randn(2, 5, 10, n, device="cuda") for n in (12, 16, 43)]
    c = c[:, :, 0]
    edge = torch.randn(2, 5, 10, 10, 11, device="cuda")
    live = torch.ones_like(x[..., 0])
    live[:, :, 3] = 0
    live[:, :, 7] = 0
    perm = [1, 4, 3, 0, 2, 6, 5, 9, 8, 7]
    with torch.no_grad():
        win, states = net(x, h, edge, live, c, True)
        new, slots = net(x[:, :, perm], h[:, :, perm], edge[:, :, perm][:, :, :, perm], live[:, :, perm], c, True)
        torch.testing.assert_close(new, win)
        torch.testing.assert_close(slots, states[:, :, :, perm])
        assert not states[:, :, :, [3, 7]].any()
        x[:, :, 3] = 18
        h[:, :, 7] = -12
        edge[:, :, :, 3] = 3
        edge[:, :, 7] = 5
        x[1] += 2
        changed, again = net(x, h, edge, live, c, True)
        torch.testing.assert_close(changed[0], win[0])
        torch.testing.assert_close(again[0], states[0])
    for roll in (False, True):
        net.zero_grad(set_to_none=True)
        net(x, h, edge, live, c, roll)[0].sum().backward()
        assert bool(net.w["step"].grad.abs().sum() > 0) == roll
    print("slot permutation, inactive slots, fold isolation and transition gradient checks passed")


if __name__ == "__main__":
    main()
