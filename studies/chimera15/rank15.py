"""Compare histories of the nearest and farthest player on each side at observation time."""

import torch
from maproles15 import DROP
from sequence15 import run

MODES = ("near", "far", "near_activity", "far_activity", "near_route", "far_route")


def choose(x, live):
    distance = x[:, -1, :, 33].reshape(-1, 2, 5)
    valid = live.bool().reshape(-1, 2, 5)
    nearest = valid & (distance == distance.masked_fill(~valid, torch.inf).amin(2, keepdim=True))
    farthest = valid & (distance == distance.masked_fill(~valid, -torch.inf).amax(2, keepdim=True))
    ok = (nearest.sum(2) == 1) & (farthest.sum(2) == 1) & (valid.sum(2) >= 2)
    return tuple((m & ok[:, :, None]).flatten(1) for m in (nearest, farthest))


def mask(inputs, mode):
    c, x, live = inputs
    near, far = choose(x, live)
    take = near if mode.startswith("near") else far
    if mode.endswith("_activity"):
        idx = (*DROP["movement"], *DROP["orientation"], 10, 11, 12, 56, 57, 58, 67, 68, 69)
    elif mode.endswith("_route"):
        idx = DROP["routes"]
    else:
        idx = [j for j in range(76) if j not in (13, 14)]
    channels = torch.zeros(76, dtype=torch.bool, device=x.device)
    channels[list(idx)] = True
    return c, x.masked_fill(take[:, None, :, None] & channels, 0), live


def check():
    torch.manual_seed(15)
    x = torch.randn(8, 17, 10, 76)
    c = torch.randn(8, 55)
    live = torch.ones(8, 10, dtype=torch.bool)
    live[0, :4] = False
    x[1, -1, 5:, 33] = 1
    order = [4, 3, 1, 0, 2, 6, 5, 8, 7, 9]
    near, far = choose(x, live)
    assert not (near & far).any() and not near[0, :5].any() and not far[1, 5:].any()
    assert (near.sum(1) == far.sum(1)).all() and near.sum() == 14
    for mode in MODES:
        _, z, _ = mask((c, x, live), mode)
        _, u, _ = mask((c, x[:, :, order], live[:, order]), mode)
        torch.testing.assert_close(z[:, :, order], u)
        torch.testing.assert_close(z[..., 13:15], x[..., 13:15])
    print("Rank checks passed", flush=True)


if __name__ == "__main__":
    check()
    run([(17, True, 1, m) for m in MODES], seeds=(315, 415, 515), prefix="rank", table="rank", transform=mask)
