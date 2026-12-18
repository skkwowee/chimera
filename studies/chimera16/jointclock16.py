"""Fit competing first elimination pair and time logits with one unresolved category."""

import sys

import numpy as np
import torch
from fallpair16 import labels
from firstrike16 import I
from history16 import OUT, development, folds, load_forecasts
from pathhit16 import build
from timedtrade16 import bins


def fit(x, mask, y, tr, te, width):
    z = x[tr]
    invalid = ~mask[tr]
    target = y[tr]
    beta = torch.zeros((x.shape[-1], width), device=x.device)
    beta[0] = -5 if width == 1 else -6
    beta.requires_grad_()
    opt = torch.optim.LBFGS([beta], max_iter=80, line_search_fn="strong_wolfe")

    def logits(feat, bad):
        a = (feat @ beta).masked_fill(bad[..., None], -100)
        return torch.nn.functional.pad(a.flatten(1), (0, 1))

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(logits(z, invalid), target) + 0.00005 * beta[1:].square().sum()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        return logits(x[te], ~mask[te]).softmax(1).cpu().numpy()


def main():
    assert "--utility" in sys.argv
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    valid, models = build(h)
    del models["straight"]
    r, e = np.where(labels(valid))
    time = bins(r, e)
    counts = (h[:, -1, :, 5] > 0).reshape(len(d), 2, 5).sum(2) / 5
    side = I // 5
    context = np.stack(
        np.broadcast_arrays(
            side,
            counts[:, side],
            counts[:, 1 - side],
            d.seconds.to_numpy()[:, None] / 100,
            h[:, -1, 0, 13, None] * side,
        ),
        -1,
    ).astype("f")
    mask = torch.as_tensor(valid, device="cuda")
    for split in ("maps", "teams"):
        result = {}
        for key in ("grid", "reverse", "flat", "speed"):
            width = 1 if key == "flat" else 3
            target = np.full(len(d), 50 * width)
            target[r] = e * width + (time if width == 3 else 0)
            y = torch.as_tensor(target, device="cuda")
            z = models["grid" if key in ("flat", "speed") else key]
            if key == "speed":
                z = z[:, :, :-12]
            x = torch.as_tensor(np.dstack([z, context]), device="cuda")
            p = np.full((n, 50 * width + 1), np.nan)
            for _, _, tr, te in folds(d, split == "maps"):
                p[te] = fit(x, mask, y, tr.copy(), te.copy(), width)
            np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
            result[key] = p[:, :-1].reshape(n, 50, width)
            assert result[key][~valid[:n]].max() < 1e-8
            print(split, key, flush=True)
            del x
        np.savez(OUT / f"jointclock-{split}-local.npz", **result)


if __name__ == "__main__":
    main()
