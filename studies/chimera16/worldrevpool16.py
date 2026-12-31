"""Learn a per-pair occurrence score without attacker labels. Development only."""

from functools import partial

import numpy as np
import torch
from worldrevgate16 import build, compare, main


def pooling(z, u, active, masks, forecasts, normalized, combine):
    n = len(active)
    count = np.bincount(u, minlength=n)
    assert (count > 0).all() and (z[:, 0] == 1).all() and (np.diff(u) >= 0).all()
    # Independently shuffle each column within the same trigger. Exact marginals are retained.
    broken = z.copy()
    rng = np.random.default_rng(16)
    for ix in np.split(np.arange(len(u)), count.cumsum()[:-1]):
        broken[ix] = rng.permuted(z[ix], axis=0)
    np.testing.assert_allclose(
        np.add.reduceat(z, count.cumsum() - count), np.add.reduceat(broken, count.cumsum() - count), atol=1e-10
    )
    np.testing.assert_array_equal(
        np.maximum.reduceat(z, count.cumsum() - count), np.maximum.reduceat(broken, count.cumsum() - count)
    )

    # Use one instance per actual pair, with no duplicate return-time slots.
    def gpu(a):
        return torch.as_tensor(a, dtype=torch.float64, device="cuda")

    x = gpu(np.stack([z, broken]))
    g = torch.as_tensor(u, device="cuda")
    binary = gpu(active)
    sizes = gpu(np.log(count))
    temp = gpu([1, 1, 0.5, 1])[:, None, None]
    adjustment = gpu([0, 1, 1, 1])[:, None, None]
    names = ["sum", "avg", "sharp", "shuffle"]
    out = np.full((4, n), np.nan)
    for start in range(0, len(masks), 1):
        batch = masks[start : start + 1]
        m = len(batch)
        train = gpu(np.stack([tr for tr, te in batch]))
        beta = torch.zeros(4, m, z.shape[1], device="cuda", dtype=x.dtype)
        beta[:, :, 0] = -0.6
        beta[0, :, 0] -= 3.6
        beta.requires_grad_()
        optimizer = torch.optim.LBFGS([beta], max_iter=900, tolerance_change=1e-12, line_search_fn="strong_wolfe")

        def forward(beta=beta, m=m, train=train):
            scores = torch.cat([beta[:3] @ x[0].T, beta[3:] @ x[1].T]) / temp
            rates = scores.exp()
            sums = rates.new_zeros(4, m, n).index_add_(2, g, rates)
            logits = temp * (sums.log() - adjustment * sizes)
            obj = (
                torch.nn.functional.binary_cross_entropy_with_logits(logits, binary.expand_as(logits), reduction="none")
                * train
            ).sum()
            return obj + beta[:, :, 1:].square().sum() + 0.005 * beta[:, :, 0].square().sum(), logits

        def closure(forward=forward, optimizer=optimizer):
            optimizer.zero_grad()
            loss, _ = forward()
            loss.backward()
            return loss

        optimizer.step(closure)
        closure()
        grad = beta.grad.abs().max().item()
        print("fit", start, grad, flush=True)
        assert grad < 0.01
        prob = forward()[1].detach().sigmoid().cpu().numpy()
        for j, (_, te) in enumerate(batch):
            assert np.isnan(out[:, te]).all()
            out[:, te] = prob[:, j, te]
    assert np.isfinite(out).all()
    results = {name: forecasts[name] for name in ["direct", "gate"]}
    for name, occ in zip(names, out, strict=True):
        results[name] = combine(occ, normalized)
    return results, [
        ("sum", "gate"),
        ("sum", "direct"),
        ("avg", "sum"),
        ("avg", "direct"),
        ("avg", "shuffle"),
        ("sharp", "avg"),
        ("sharp", "direct"),
    ]


if __name__ == "__main__":
    main(prepare=partial(build, extension=partial(compare, experiment=pooling)), quarter=True, prefix="worldrevpool16")
