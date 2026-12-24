"""Conditional logit over candidates, fitting on observed events and forecasting all scenarios."""

from pathlib import Path

import numpy as np
import torch
from crocoiteeuclasedimitycache16 import data
from crocoiteeuclasedimitysupport16 import folds, pop, read, weave
from crocoiteeuclaseglintrate16 import gpu


def store(key):
    return Path("/dev/shm/ch16-calico") / ("crocoiteeuclasecalico" + key + "-local.npz")


def fit(x, y, h, weights, null, pen=10):
    count = np.bincount(h)
    slots = np.arange(len(h)) - np.repeat(count.cumsum() - count, count)
    grid = np.full((len(count), count.max()), len(h))
    grid[h, slots] = np.arange(len(h))
    grid = torch.as_tensor(grid, device="cuda")
    X = gpu(x)
    Y = gpu(y)
    mask = gpu(weights)
    m = mask[:, h]
    scale = m / m.sum(1, keepdims=True)
    reg = (scale @ X.square() - (scale @ X).square()).clamp_min(0.0025) * pen
    if null:
        reg[:, 0] = 0
    w = torch.zeros_like(reg)
    for _ in range(35):
        rate = torch.exp(w @ X.T)
        denom = float(null) + torch.nn.functional.pad(rate, (0, 1))[:, grid].sum(2)
        p = rate / denom[:, h]
        grad = (m * (p - Y)) @ X + w * reg
        px = p[:, :, None] * X
        avg = torch.nn.functional.pad(px, (0, 0, 0, 1))[:, grid].sum(2)
        hes = X.T @ (m[:, :, None] * px) - avg.transpose(1, 2) @ (mask[:, :, None] * avg) + torch.diag_embed(reg)
        step = torch.linalg.solve(hes, grad[:, :, None])[:, :, 0]
        norm = (step @ X.T).abs().amax(1, keepdim=True)
        w -= step / (norm / 3).clamp_min(1)
        if norm.max().item() < 1e-6:
            break
    assert norm.max().item() < 1e-5
    return w.cpu().numpy()


def race(b, a, x, h, reads, eligible, y, null):
    if null:
        x = np.c_[np.ones(len(x)), x]
    assert (np.diff(h) >= 0).all() and np.bincount(h).min() > 0
    rows = eligible[h]
    _, group = np.unique(h[rows], return_inverse=True)
    cases = reads[eligible]
    r = a["r"][cases]
    for k, tr, te in folds(b, a["src"]):
        weights = tr[:, cases] / np.bincount(r)[r]
        weights *= 500 / weights.sum(1, keepdims=True)
        w = fit(x[rows], y[rows], group, weights, null)
        raw = np.exp(np.einsum("ij,ij->i", x, w[te[reads[h]]]))
        q = raw / (float(null) + np.bincount(h, raw)[h])
        assert np.isfinite(q).all()
        yield k, q


def inputs(a, f):
    i, u, v = a["i"], a["u"], a["v"]
    side = f["sender"]
    rev = np.full((len(a["r"]), 10, 10), -1)
    rev[i, u, v] = np.arange(len(i))
    other = rev[i, v, u]
    assert (other >= 0).all()
    base = np.c_[f["space"][side, 4:], f["move"][side], f["near"]]
    yield "base", base
    focus = f["focus"]
    state = np.c_[base, focus, f["clear"], focus * f["clear"], focus[other], f["clear"][other]]
    yield "now", state
    z = read("ray", pop)
    for tag, line in [("motion", z["drift"]), ("lag", read("lag", pop)["lag"]), ("wrong", z["wrong"])]:
        path = np.c_[line[:, :2].mean(1), line[:, 2:].mean(1), line.mean(1) * focus]
        yield tag, np.c_[state, path]
        if tag == "motion":
            yield "cue", np.c_[state, path, f["cue"][side], f["past"][side]]


def main():
    b, *_ = data()
    a = read("data", weave)
    f = read("field", pop)
    h = f["receiver"]
    order = np.argsort(h, kind="stable")
    reads = f["h"]
    eligible = (a["victim"][reads] == f["j"]) & a["yes"][reads]
    y = a["actor"][a["i"]] == a["u"]
    np.testing.assert_array_equal(np.bincount(h, y)[eligible], 1)
    out = {}
    for name, x in inputs(a, f):
        for k, q in race(b, a, x[order], h[order], reads, eligible, y[order], False):
            out[k + name] = q[np.argsort(order)]
        print(name, flush=True)
    np.savez(store("fit"), **out)


if __name__ == "__main__":
    main()
