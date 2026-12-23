"""Train only on ordered deaths to separate which player dies from whether anyone dies."""

import numpy as np
import torch
from crocoiteeuclaseumbernet16 import SPLITS, batches, dest, gpu, load, local, path


def predict(x, live, w):
    logits = (x.flatten(0, 1) @ w).reshape(len(w), len(x), 10)
    return logits.masked_fill(~live, -1e6).softmax(2) * live


def fit(x, live, y, tr, penalty=8):
    train = gpu(tr)[:, :, None]
    reg = torch.eye(x.shape[2], device=x.device, dtype=x.dtype) * penalty
    w = x.new_zeros(len(tr), x.shape[2], 1)
    for _ in range(24):
        p = predict(x, live, w)
        grad = x.flatten(0, 1).T @ ((p - y) * train).flatten(1).unsqueeze(2) + reg @ w
        weighted = x * (p * train).unsqueeze(3)
        mean = weighted.sum(2)
        h = x.flatten(0, 1).T @ weighted.flatten(1, 2) + reg - mean.transpose(1, 2) @ mean
        step = torch.linalg.solve(h, grad)
        norm = step.abs().amax((1, 2), keepdim=True)
        w -= step / (norm / 1.25).clamp_min(1)
        if norm.max().item() < 1e-7:
            break
    assert norm.max().item() < 1e-6
    return w


def main():
    b, _, _, _ = load()
    with np.load(path("data")) as f:
        a = dict(f)
    live = gpu(a["live"]).bool()
    y = gpu(a["y"])
    out = {}
    with np.load(local("flash")) as f:
        for h in (16, 32):
            event = a["y"].any(1) & a[str(h) + "_valid"]
            for tag in ("dosemotion", "response", "nonemotion"):
                for tick in (0, h):
                    x = gpu(f[f"{tick}_{tag}"][:, :, 1:])
                    for split in SPLITS:
                        p = np.zeros_like(a["y"], float)
                        for tr, te in batches(b, split):
                            w = fit(x, live, y, tr & event)
                            rows, cols = np.where(te)
                            p[cols] = predict(x, live, w).cpu().numpy()[rows, cols]
                        np.testing.assert_allclose(p.sum(1), a["live"].any(1), atol=1e-7)
                        out[f"{split}_{h}_{tick}_{tag}"] = p
                    print(h, tag, tick)
    np.savez(dest("cond"), **out)


if __name__ == "__main__":
    main()
