"""Marginalize the first death, using exact first-bin mass and midpoint quadrature."""

import numpy as np
import torch
from crocoiteeuclaseopalinelaw16 import path as old
from crocoiteeuclasepearlnet16 import MODES, SPLITS, allowed, design, load, path


def first_mass(rate, a, step):
    q, i, k = a["q"], a["i"], a["k"]
    total = rate.sum((1, 2))
    link = rate[q, i, k]
    quiet = np.exp(-total.sum(1))
    start = np.c_[np.ones(len(total)), np.exp(-total.cumsum(1))[:, :3]]
    mass = []
    for t in range(0, 128, step):
        j = t // 32
        v = total[:, j]
        alive = start[:, j] * np.exp(-v * (t % 32) / 32)
        frac = np.divide(-np.expm1(-v * step / 32), v, out=np.zeros_like(v), where=v > 0)
        mass.append(link[:, j] * (alive * frac)[q])
    out = np.stack(mass, 1)
    np.testing.assert_allclose(quiet + np.bincount(q, weights=out.sum(1)), 1, atol=1e-9)
    return quiet, out


def gpu(v):
    return torch.as_tensor(v, dtype=torch.float64, device="cuda")


def forecast(eta, w, lag, legal):
    left = (128 - lag) / 64
    prob = 0.0
    alive = 1.0
    for j in range(eta.shape[1]):
        dt = (
            left
            if eta.shape[1] == 1
            else (torch.minimum(left, torch.full_like(left, 0.5)) if j == 0 else (left - 0.5).clamp_min(0))
        )
        rate = torch.exp(eta[:, j] + w[:, j] * (lag / 128)) * legal
        total = rate.sum(-1, keepdim=True)
        move = -torch.expm1(-total * dt)
        prob = prob + alive * rate * (move / total.clamp_min(1e-15))
        alive = alive * (1 - move)
    return torch.cat([alive, prob], -1)


def run(b, a, split, mode, beta, step, quiet, mass):
    q, i = a["q"], a["i"]
    sel = a["selected"]
    x = design(a, mode)
    legal = allowed(a)
    folds = b[split + "_te"].argmax(0)[q]
    eta = np.empty((len(q), beta.shape[1], 4))
    for h in range(len(beta)):
        ix = np.flatnonzero(folds == h)
        eta[ix] = (x[ix] @ beta[h, :, :, :-1].reshape(-1, x.shape[1]).T).reshape(len(ix), -1, 4)
    slope = beta[folds, :, :, -1]
    diag = forecast(gpu(eta[sel]), gpu(slope[sel]), gpu(a["lag"][:, None]), gpu(legal[sel])).cpu().numpy()
    joint = np.empty((len(q), 5))
    for lo in range(0, len(q), 32768):
        rows = slice(lo, lo + 32768)
        v, w, mask, weight = map(gpu, (eta[rows], slope[rows], legal[rows], mass[rows]))
        tot = 0.0
        for h, t in enumerate(range(0, 128, step)):
            lag = gpu(t + 0.5 * step)
            tot = tot + forecast(v, w, lag, mask) * weight[:, h : h + 1]
        joint[rows] = tot.cpu().numpy()
    assert np.isfinite(joint).all()
    pred = np.zeros((len(quiet), 11))
    pred[:, 0] = quiet
    for j in range(5):
        col = 1 + i // 5 if j == 0 else 2 + 4 * (i // 5) + j
        np.add.at(pred, (q, col), joint[:, j])
    np.testing.assert_allclose(pred.sum(1), 1, atol=1e-8)
    return pred, diag, joint


def main():
    b, _, _, _ = load()
    with np.load(path("data")) as f:
        a = dict(f)
    out = {}
    with np.load(path("net")) as f, np.load(old("gradient")) as g, np.load(old("hybrid")) as h:
        for split in SPLITS:
            k = split + "_"
            rate = g[split].astype(float) * 1.025
            for step in (8, 2):
                quiet, mass = first_mass(rate, a, step)
                np.testing.assert_allclose(quiet, h[k + "adjust_order"][:, -1, 0], atol=1e-7)
                for mode in MODES if step == 8 else ("project", "timed"):
                    pred, diag, _ = run(b, a, split, mode, f[k + mode], step, quiet, mass)
                    key = k + mode + ("" if step == 8 else "_fine")
                    out[key] = pred
                    out[key + "_diag"] = diag
                print(split, step, torch.cuda.max_memory_allocated())
    np.savez(path("law"), **out)


if __name__ == "__main__":
    main()
