"""Test facing relative to each focal location alongside projected displacement."""

import sys

import torch
from pairfuture15 import run, score
from pairproject15 import project


def features(x):
    e = project(x)
    anchor = x[:, -1, :, None, :3]
    for t, index in ((-1, 9), (-3, 10)):
        other = x[:, t, None]
        delta = (anchor - other[..., :3]) * x.new_tensor([2.0, 2.0, 0.6])
        dot = delta[..., 0] * other[..., 4] + delta[..., 1] * other[..., 3]
        e[..., index] = dot / delta.norm(dim=-1).clamp_min(0.001)
    return e


def transform(original, mode):
    c, x, alive = original
    e = torch.cat([features(chunk) for chunk in x.split(512)])
    if mode == "static":
        e[..., 3:] = 0
    assert torch.isfinite(e).all()
    return c, torch.cat([x[:, -1:], e.reshape(len(x), 1, 10, -1)], -1), alive


def check():
    x = torch.zeros(1, 17, 10, 76)
    x[0, :, 1, 0] = 0.5
    x[0, -1, 1, 4] = -1
    x[0, -3, 1, 4] = 1
    e = features(x)
    torch.testing.assert_close(e[0, 0, 1, 9:11], torch.tensor([1.0, -1.0]))
    torch.testing.assert_close(e[0, 1, 0, 9:11], torch.zeros(2))
    torch.testing.assert_close(e[..., :9], project(x)[..., :9])
    torch.testing.assert_close(e[..., 11:], project(x)[..., 11:])


if __name__ == "__main__":
    transfer = "--maps" in sys.argv
    if "--score" in sys.argv:
        from pairprior15 import main

        score(transfer, "pairlook")
        main(transfer, "pairlook")
    else:
        check()
        run(transfer, "--test" in sys.argv, transform, "pairlook")
