"""Piecewise exponential competition between legal second pairs, per half-second at risk."""

import numpy as np
import torch
from crocoiteeuclasefoamanswer16 import ALLOW, ROLE, SPLITS, data, gpu, inputs, load
from crocoiteeuclasefoamtime16 import OUT

MODES = ("constant", "common", "clock", "motion", "sight", "helper", "wrong", "sync")


def store(k):
    return OUT / ("crocoiteeuclaseglint" + k + "-local.npz")


def basis(name):
    x = np.broadcast_to(np.eye(6)[:, None, :], (6, 4, 6))
    if name == "constant":
        return x[:, :, :0]
    if name == "common":
        return x * 2
    return np.concatenate([x * 2, np.eye(24).reshape(6, 4, 24) * 2], 2)


def features(f, r, j, name):
    return inputs(f, r, j, "clock" if name in ("common", "constant") else name)


def fit(x, y, e, train, penalty=8):
    k = x.shape[1]
    reg = torch.eye(k, dtype=x.dtype, device=x.device) * penalty
    reg[0, 0] = 0
    w = gpu(np.zeros((len(train), k)))
    w[:, 0] = -5
    m = gpu(train)
    for _ in range(45):
        mu = torch.exp(w @ x.T) * e * m
        grad = (mu - m * y) @ x + w @ reg
        h = x.float().T @ (mu.float()[:, :, None] * x.float())
        step = torch.linalg.solve(h.double() + reg, grad[:, :, None])[:, :, 0]
        norm = step.abs().amax(1, keepdim=True)
        w -= step / (norm / 0.7).clamp_min(1)
        if norm.max().item() < 1e-7:
            break
    assert norm.max().item() < 1e-6
    return w.cpu().numpy()


def main():
    b, _, _, _ = load()
    f = data()
    r, j = np.where(f["y"] & f["keep"][:, None])
    first, second = f["times"][r].T
    gap = np.minimum(second, 192) - first
    duration = ((gap[:, None] - 32 * np.arange(6)) / 32).clip(0, 1)
    np.testing.assert_allclose(duration.sum(1) * 32, gap)
    i, a, t = np.where((f["mask"][r] & ALLOW[j])[:, :, None] & (duration[:, None, :] > 0))
    role = ROLE[j[i], a].argmax(1)
    y = f["follow"][r[i], a] & (t == (gap[i] - 1) // 32)
    assert y.sum() == f["follow"][r].sum()
    e = gpu(duration[i, t])
    print(len(i), y.sum(), np.bincount(t[y]))
    out = {}
    for name in MODES:
        v = features(f, r, j, name)
        x = gpu(np.c_[v[i, a], basis(name)[t, role]])
        for split in SPLITS:
            tr = b[split + "_tr"][:, r[i]]
            out[split + "_" + name] = np.vstack(
                [fit(x, gpu(y), e, part) for part in np.array_split(tr, (len(tr) + 5) // 6)]
            )
        print(name)
    np.savez(store("rate"), **out)


if __name__ == "__main__":
    main()
