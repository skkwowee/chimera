"""Use graph proximity for both ten-second partner labels and pair inputs."""

import sys

import torch
from partner15 import Partners, run, transform
from partnerpath15 import geometry

MODES = ("moving", "direct", "frozen", "current")


def augment(original, mode, paths):
    c, x, alive = transform(original, "moving")
    if mode == "direct":
        return c, x, alive
    e = x[:, 0, :, 76:].reshape(len(x), 10, 10, 18)
    g = paths[:, 0].clamp_max(5)
    e[..., 0] = g
    e[..., 2] = torch.exp(-g)
    # Substitute two historical changes, keeping the joint Euclidean projections.
    for idx, offset in ((1, 4), (2, 14)):
        e[..., offset] = 0 if mode == "frozen" else (paths[:, idx] - g).clamp(-5, 5)
    return c, x, alive


def check():
    x = torch.randn(4, 17, 10, 76)
    c = torch.randn(4, 55)
    a = torch.ones(4, 10, dtype=torch.bool)
    order = [1, 2, 4, 0, 3, 9, 5, 8, 6, 7]
    path = torch.rand(4, 3, 10, 10) * 4
    for mode in MODES:
        net = Partners(mode).eval()
        inputs = augment((c, x, a), mode, path)
        y = net(*inputs)
        logit = net.logits
        permuted = augment((c, x[:, :, order], a), mode, path[:, :, order][:, :, :, order])
        torch.testing.assert_close(net(*permuted), y)
        torch.testing.assert_close(net.logits, logit[:, :, order][:, :, :, order])
        if mode != "direct":
            torch.testing.assert_close(inputs[1][:, 0, :, 76:].reshape(4, 10, 10, 18)[..., 0], path[:, 0])


def train(transfer, test):
    from features14 import development

    d, h, r, _ = development()
    path = geometry(d, h, r)
    check()
    route = torch.tensor(path, device="cpu" if test else "cuda") / 1000

    def view(original, mode):
        return augment(original, mode, route)

    run(transfer, test, 2, transform if test else view, MODES, "partnernav", gap=path[:, 0])


if __name__ == "__main__":
    transfer = "--maps" in sys.argv
    if "--score" in sys.argv:
        from checksteady15 import main

        main(transfer, False, study=("partnernav", MODES))
    else:
        train(transfer, "--test" in sys.argv)
