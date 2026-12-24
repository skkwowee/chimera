"""Predict the directed first pair conditional on the first time bin, without a no-kill option."""

import numpy as np
import torch
from crocoiteeuclaseglintrate16 import gpu
from crocoiteeuclaseweavedata16 import data, folds, read, store


def solve(x, mask, y, tr):
    # Hessian is E[xx'] - E[x]E[x]' within each read.
    n, d = x.shape[0], x.shape[-1]
    flat = x.reshape(-1, d)
    penalty = 8 * torch.eye(d, device=x.device, dtype=x.dtype)
    m = gpu(tr)
    w = gpu(np.zeros((len(tr), d)))
    for _ in range(20):
        score = (w @ flat.T).reshape(len(m), n, -1)
        p = score.masked_fill(~mask, -torch.inf).softmax(2)
        grad = ((p - y) * m[:, :, None]).flatten(1) @ flat + w @ penalty
        mean = (p.transpose(0, 1) @ x).transpose(0, 1)
        second = flat.float().T @ ((p * m[:, :, None]).flatten(1)[:, :, None].float() * flat.float())
        h = second.double() - mean.transpose(1, 2) @ (mean * m[:, :, None]) + penalty
        step = torch.linalg.solve(h, grad[:, :, None])[:, :, 0]
        norm = step.abs().amax(1, keepdim=True)
        w -= step / (norm / 2).clamp_min(1)
        if norm.max().item() < 1e-6:
            break
    assert norm.max().item() < 1e-5
    return w.cpu().numpy()


def features(z, tag):
    if tag == "base":
        return z["state"]
    if tag in ["sound", "other", "help"]:
        return np.c_[z["state"], z["now"], z[tag]]
    return np.c_[z["state"], z[tag]]


def timed(x, early):
    return np.c_[x, x[:, 15:] * early[:, None]]


def fitall(h, z, x, b):
    i = h["i"]
    eligible = h["yes"]
    sel = eligible[i]
    row = eligible.cumsum()[i[sel]] - 1
    col = h["u"][sel] * 5 + h["v"][sel] % 5
    a = timed(x[sel], h["dt"][i[sel]] <= 64)
    train = np.zeros((eligible.sum(), 50, a.shape[1]))
    mask = np.zeros(train.shape[:2], bool)
    y = np.zeros_like(mask)
    train[row, col] = a
    mask[row, col] = True
    y[row, col] = z["yes"][sel]
    assert y.sum(1).min() == y.sum(1).max() == 1
    xt, mt, yt = gpu(train), gpu(mask).bool(), gpu(y)
    for k, tr, _te in folds(b, h["src"]):
        weights = tr[:, eligible] / np.bincount(h["r"])[h["r"][eligible]]
        weights *= 2000 / weights.sum(1, keepdims=True)
        w = np.vstack([solve(xt, mt, yt, part) for part in np.array_split(weights, (len(weights) + 5) // 6)])
        yield k, w


def distribution(h, x, w, te):
    n = int(h["size"])
    i = h["i"]
    m = np.searchsorted(i, n)
    start = np.r_[0, np.flatnonzero(np.diff(i[:m])) + 1]
    idx = te[i[:m]]

    def dot(a, b):
        return np.einsum("ij,ij->i", a, b[idx])

    late = dot(x[:m], w[:, : x.shape[1]])
    early = late + dot(x[:m, 15:], w[:, x.shape[1] :])
    p = np.exp(np.c_[early, late])
    p /= np.add.reduceat(p, start, axis=0)[i[:m]]
    np.testing.assert_allclose(np.add.reduceat(p, start, axis=0), 1)
    return p


def main():
    b, *_ = data()
    h = read("data", store)
    z = read("features", store)
    out = {}
    for tag in ["base", "now", "wrong", "old", "fixed", "moved", "sound", "other", "help"]:
        x = features(z, tag)
        for k, w in fitall(h, z, x, b):
            out[k + tag] = w
        print(tag, flush=True)
    np.savez(store("choice"), **out)


if __name__ == "__main__":
    main()
