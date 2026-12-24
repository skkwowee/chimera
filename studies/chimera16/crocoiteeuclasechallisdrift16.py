"""Predict conditional updates of a cross-fitted teacher on a log-odds offset."""

import numpy as np
import torch
from crocoiteeuclasechallisbase16 import data, folds, load, read, store
from crocoiteeuclaseglintrate16 import gpu
from scipy.special import expit, logit


def designs(f):
    yield "bias", np.empty((len(f["now"]), 0))
    yield "state", f["state"]
    for name in ["old", "swap", "pre", "now"]:
        yield name, np.c_[f["state"], f[name]]
        yield name + "role", np.c_[f["state"], f[name], f[name + "role"]]
    now = np.c_[f["state"], f["now"]]
    for key in ["nowhelp", "swaphelp", "nowcue", "swapcue", "damage"]:
        yield key, np.c_[now, f[key]]


def update(x, offset, y, w, pen):
    X = gpu(np.c_[np.ones(len(x)), x])
    mask = gpu(w)
    target = gpu(y)
    base = gpu(offset)
    m = mask / mask.sum(1, keepdims=True)
    reg = (m @ X.square() - (m @ X).square()).clamp_min(0.0025) * pen
    reg[:, 0] = pen * 0.1
    coef = torch.zeros_like(reg)
    for _ in range(25):
        p = torch.sigmoid(base + coef @ X.T)
        grad = ((p - target) * mask) @ X + reg * coef
        hes = X.T @ ((mask * p * (1 - p))[:, :, None] * X) + torch.diag_embed(reg)
        step = torch.linalg.solve(hes, grad[:, :, None])[:, :, 0]
        coef -= step
        if step.abs().max().item() < 1e-6:
            break
    assert step.abs().max().item() < 1e-5
    return coef.cpu().numpy()


def log(p):
    return logit(p.clip(1e-6, 1 - 1e-6))


def main():
    b, *_ = data()
    _, o, _, _, _, ix, r, y, *_ = load()
    q = read("teacher", store)
    f = read("field", store)
    out = dict(y=y)
    for k, tr, te in folds(b, o["src"][ix]):
        w = tr / np.bincount(r)[r]
        w *= 500 / w.sum(1, keepdims=True)
        offset = log(q[k + "current"])
        base = log(q[k + "outer"][te, np.arange(len(te))])
        labels = np.dstack([q[k + "target"], np.broadcast_to(y, tr.shape)])
        for tag, x in designs(f):
            results = []
            for j in range(labels.shape[2]):
                coef = update(x, offset, labels[:, :, j], w, 25)[te]
                results.append(expit(base + coef[:, 0] + (coef[:, 1:] * x).sum(1)))
            out[k + tag] = np.column_stack(results)
        print(k, flush=True)
    np.savez(store("drift"), **out)


if __name__ == "__main__":
    main()
