"""Fit one conditional distribution over legal shooter and victim pairs given a death."""

import numpy as np
import torch
from crocoiteeuclasexylemnet16 import SPLITS, batches, gpu, load, pack, path, store


def predict(x, mask, w):
    z = (x.flatten(0, 1) @ w).reshape(len(w), len(x), x.shape[1])
    return torch.softmax(z.masked_fill(mask == 0, -torch.inf), 2)


def solve(x, live, y, tr, penalty=8):
    m = x.shape[2]
    ridge = torch.eye(m, device=x.device, dtype=x.dtype) * penalty
    w = gpu(np.zeros((len(tr), m, 1)))
    train = gpu(tr)[:, :, None]
    for _ in range(30):
        p = predict(x, live, w)
        grad = x.flatten(0, 1).T @ ((p - y) * train).flatten(1).unsqueeze(2) + ridge @ w
        weighted = x * (p * train).unsqueeze(3)
        mean = weighted.sum(2)
        h = x.flatten(0, 1).T @ weighted.flatten(1, 2) + ridge - mean.transpose(1, 2) @ mean
        step = torch.linalg.solve(h, grad)
        norm = step.abs().amax((1, 2), keepdim=True)
        w -= step / (norm / 1.25).clamp_min(1)
        if norm.max().item() < 1e-7:
            break
    assert norm.max().item() < 1e-6
    return w


MODES = dict(
    range="range",
    locked="range old oldhelp",
    aim="range aim aimhelp",
    lead="range aim lead",
    help="range aim lead leadhelp",
    wrong="range aim wrong wronghelp",
    cue="range aim lead leadhelp cue",
    stale="range aim lead leadhelp stale",
    shuffle="range aim lead leadhelp shuffle",
)


def features(f, tick, tag):
    return np.dstack([f[str(tick) + "_" + j] for j in ["slots", *MODES[tag].split()]])


def fit(b, f, x, keep):
    out = {}
    live = gpu(f["mask"])
    train = x[keep]
    m = live[keep]
    y = gpu(f["y"][keep])
    for split in SPLITS:
        p = np.zeros_like(f["y"], float)
        for tr, te in batches(b, split):
            w = solve(train, m, y, tr[:, keep])
            pack(p, predict(x, live, w), te)
        np.testing.assert_allclose(p.sum(1), 1)
        assert not p[~f["mask"]].any()
        out[split] = p
    return out


def main():
    b, _, _, _ = load()
    with np.load(path("data")) as f:
        keep = f["32_valid"] & f["ok"] & f["y"].any(1)
    out = {}
    with np.load(store("data")) as f:
        cache = dict(f)
        for tick in (32, 0):
            for tag in MODES:
                if tick == 0 and tag not in ("help", "cue", "aim"):
                    continue
                x = gpu(features(cache, tick, tag))
                for split, p in fit(b, cache, x, keep).items():
                    out[f"{split}_{tick}_{tag}"] = p
                print(tick, tag, torch.cuda.max_memory_allocated())
    np.savez(store("pair"), **out)


if __name__ == "__main__":
    main()
