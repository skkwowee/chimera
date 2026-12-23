"""Fit a quiet category alongside the fifty directed gun pair candidates."""

import numpy as np
import torch
from crocoiteeuclasexylemnet16 import SPLITS, batches, gpu, load, pack, path, store


def predict(x, mask, w):
    z = (x.flatten(0, 1) @ w).reshape(len(w), len(x), x.shape[1])
    a = z.exp() * mask
    return a / (1 + a.sum(2, keepdim=True))


def solve(x, live, y, tr, penalty=8):
    m = x.shape[2]
    ridge = torch.eye(m, device=x.device, dtype=x.dtype) * penalty
    w = gpu(np.zeros((len(tr), m, 1)))
    ridge[0, 0] = 0
    w[:, 0] = -5
    train = gpu(tr)[:, :, None]
    for _ in range(30):
        p = predict(x, live, w)
        grad = x.flatten(0, 1).T @ ((p - y) * train).flatten(1).unsqueeze(2) + ridge @ w
        weighted = x * (p * train).unsqueeze(3)
        mean = weighted.sum(2)
        h = x.flatten(0, 1).T @ weighted.flatten(1, 2) + ridge - mean.transpose(1, 2) @ mean
        del weighted
        step = torch.linalg.solve(h, grad)
        norm = step.abs().amax((1, 2), keepdim=True)
        w -= step / (norm / 1.25).clamp_min(1)
        if norm.max().item() < 1e-7:
            break
    assert norm.max().item() < 1e-6
    return w


from crocoiteeuclasexylempair16 import features


def fit(b, f, x, keep):
    out = {}
    live = gpu(f["mask"])
    train = x[keep]
    m = live[keep]
    y = gpu(f["y"][keep])
    for split in SPLITS:
        p = np.zeros_like(f["y"], float)
        for tr, te in batches(b, split):
            for ix in range(0, len(tr), 4):
                part = tr[ix : ix + 4]
                w = solve(train, m, y, part[:, keep])
                pack(p, predict(x, live, w), te[ix : ix + 4])
        assert (p.sum(1) < 1).all() and np.isfinite(p).all()
        assert not p[~f["mask"]].any()
        out[split] = p
    return out


def main():
    b, _, _, _ = load()
    with np.load(path("data")) as f:
        keep = f["32_valid"] & f["ok"]
    out = {}
    with np.load(store("data")) as f:
        cache = dict(f)
        for tick in (32, 0):
            for tag in ("help", "cue"):
                if tick == 0 and tag == "aim":
                    continue
                raw = features(cache, tick, tag)
                x = gpu(np.dstack([np.ones_like(raw[:, :, :1]), raw]))
                for split, p in fit(b, cache, x, keep).items():
                    out[f"{split}_{tick}_{tag}"] = p
                print(tick, tag, torch.cuda.max_memory_allocated())
    np.savez(store("race"), **out)


if __name__ == "__main__":
    main()
