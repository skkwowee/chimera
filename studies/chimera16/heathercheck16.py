"""Heather. Check the return-risk expansion by exhaustive enumeration.

Tiny synthetic CPU test. Two parameter sets, varied live masks and
three conditional models. Sum over all time, victim, shooter and
survivor combinations, verify agreement before training. Verify the
independent network factorizes and check a backward pass. No data.
"""

from contextlib import ExitStack
from unittest.mock import patch

import estuarynet16 as cast
import heatherchain16 as chain
import heathernet16 as net
import numpy as np
import torch
import willowfinnet16 as base
from dahliabank16 import K, V
from gentianprice16 import law


def brute(out, live):
    (first, credit, after), *_ = out
    n, m = live.shape[:2]
    first = first.double().softmax(-1).numpy()
    credit = credit.double().softmax(-1).numpy()
    probs = after.double().clamp(-12, 12).sigmoid().numpy()
    actor = np.arange(10)
    total = np.zeros((n, m, 1024))
    total[:, :, 0] = first[:, :, 20]
    for t in range(2):
        for v in range(10):
            for k in range(6):
                opp = (1 - v // 5) * 5 + k if k < 5 else 10
                role = (actor // 5 != v // 5) * 1 + (actor == opp)
                weight = first[:, :, 10 * t + v] * credit[:, :, t, v, k]
                rates = probs[:, :, t][:, :, actor, role] * live.numpy()
                rates[:, :, v] = 1
                dist = law(rates.reshape(-1, 10)).reshape(n, m, 1024)
                total += weight[..., None] * dist
    return total


def check():
    torch.manual_seed(42)
    n, m = 2, 3
    live = torch.rand(n, m, 10) > 0.25
    live[:, :, [0, 5]] = True
    live[0, 0] = False
    live[0, 0, [0, 5]] = True
    op = live[:, :, V] & live[:, :, K]
    args = (torch.randn(n, m, 10, 32), torch.randn(n, m, 50, 16), torch.randn(n, m, 8), live, op, torch.zeros(n, m, 1))
    for key in (*chain.MAIN, "independent", "graph"):
        model = (chain.Sequence if key in chain.MAIN else net.Losses)(n, 32, 16, 8, key)
        model.eval()
        out = model(*args)
        with torch.no_grad():
            pred = model.predict(out, None, live, op).numpy()[:, :, :1024]
            np.testing.assert_allclose(pred.sum(2), 1, atol=1e-6)
            assert not (pred @ net.STATES)[~live.numpy()].any()
            if key in chain.MAIN:
                np.testing.assert_allclose(pred, brute(out, live), atol=5.0e-7)
            if key == "independent":
                p = (pred @ net.STATES).reshape(-1, 10)
                np.testing.assert_allclose(pred.reshape(-1, 1024), law(p), atol=5.0e-7)
        actor = torch.zeros(n, m, 10, 4, dtype=torch.long)
        actor[:] = torch.tensor([40, 0, 10, 2])
        hit = torch.zeros(n, m, dtype=torch.long)
        if key in chain.MAIN:
            hit = torch.tensor([512, 0, 0, 5]).expand(n, m, 4).clone()
            hit[1] = torch.tensor([0, 20, 5, 10])
        loss = model.loss(out, torch.zeros(n, m), actor, hit, live, op)
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        print(key, float(loss.detach()))


if __name__ == "__main__":
    with ExitStack() as stack:
        for module in [cast, base, net, chain]:
            stack.enter_context(patch.object(module, "DEVICE", "cpu"))
        check()
