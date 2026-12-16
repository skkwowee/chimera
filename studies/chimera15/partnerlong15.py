"""Forecast the nearest players ten seconds out and rotate only edge velocities."""

import sys

import torch
from partner15 import run, transform

MODES = ("moving", "swapped", "current", "static")


def rotate(x, active):
    n = len(x)
    mask = active.bool().reshape(-1, 5)
    order = torch.argsort((~mask).long(), dim=1, stable=True)
    index = order.gather(1, mask.long().cumsum(1) % mask.sum(1, keepdim=True).clamp_min(1))
    shift = (x[..., :3] - x[:, -1:, :, :3]).transpose(1, 2).reshape(-1, 5, x.shape[1], 3)
    other = shift.gather(1, index[:, :, None, None].expand_as(shift))
    delta = torch.where(mask[:, :, None, None], other, shift).reshape(n, 10, x.shape[1], 3).transpose(1, 2)
    z = x.clone()
    z[..., :3] = x[:, -1:, :, :3] + delta
    return z


def view(original, mode):
    if mode != "swapped":
        return transform(original, mode)
    c, x, a = original
    return transform((c, rotate(x, a), a), mode)


def check():
    x = torch.randn(20, 17, 10, 76)
    a = torch.rand(20, 10) > 0.4
    a[0] = True
    a[1] = False
    z = rotate(x, a)
    torch.testing.assert_close(z[:, -1], x[:, -1])
    torch.testing.assert_close(x[..., 3:], z[..., 3:])

    def shifts(v):
        return (v[..., :3] - v[:, -1:, :, :3]).reshape(20, 17, 2, 5, 3).sort(3).values

    torch.testing.assert_close(shifts(x), shifts(z))
    assert not torch.allclose(x[0], z[0])
    torch.testing.assert_close(x[1], z[1])


if __name__ == "__main__":
    transfer = "--maps" in sys.argv
    if "--score" in sys.argv:
        from checksteady15 import main

        main(transfer, False, study=("partnerlong", MODES))
    else:
        check()
        run(transfer, "--test" in sys.argv, 2, view, MODES, "partnerlong")
