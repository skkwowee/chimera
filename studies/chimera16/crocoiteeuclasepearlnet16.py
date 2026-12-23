"""Train cause-specific second-kill intensities on observed first deaths only."""

import itertools

import numpy as np
import torch
from crocoiteeuclaseopalinerace16 import SPLITS, order
from crocoiteeuclasepearldata16 import load, path

MODES = ("base", "move", "now", "project", "wrong", "reverse", "prior", "cue", "old", "peer", "timed", "strong")


def design(a, mode):
    x = a["base"]
    if mode == "base":
        return x
    x = np.c_[x, a["motion"]]
    if mode == "move":
        return x
    if mode in ("now", "wrong", "reverse", "prior"):
        return np.c_[x, a[mode]]
    x = np.c_[x, a["project"]]
    if mode in ("cue", "old", "peer"):
        return np.c_[x, a[mode]]
    return x


def allowed(a):
    ally = a["base"][:, 4] > 0
    other = a["base"][:, 5] > 0
    return np.stack([ally, ally, ally & other, ally & other], 1)


def windows(mode):
    return np.array([0, 32, 128]) if mode == "timed" else np.array([0, 128])


def train(x, y, exposure, tr, penalty):
    def gpu(v):
        return torch.as_tensor(v, dtype=torch.float64, device="cuda")

    a = gpu(x)
    w = gpu(tr)
    length = gpu(exposure)
    event = gpu(y)
    ridge = penalty * torch.eye(x.shape[-1], dtype=a.dtype, device="cuda")
    ridge[0, 0] = 0.05
    output = []
    for cause in range(y.shape[1]):
        wt = w * length[:, cause]
        target = (w * event[:, cause]) @ a
        beta = torch.zeros_like(target)
        beta[:, 0] = -3
        for _ in range(40):
            mass = (beta @ a.T).exp() * wt
            grad = mass @ a - target + beta @ ridge
            h = a.T @ (mass[:, :, None] * a) + ridge
            step = torch.linalg.solve(h, grad.unsqueeze(-1)).squeeze(-1)
            norm = step.abs().amax(1, keepdim=True)
            beta -= step / (norm / 1.5).clamp_min(1)
            if norm.max().item() < 1e-8:
                break
        assert norm.max().item() < 1e-6
        output.append(beta.cpu().numpy())
    return np.stack(output, 1)


def main():
    b, _, _, _ = load()
    out = {}
    with np.load(path("data")) as f:
        a = dict(f)
    h = a["hit"]
    rows = a["selected"]
    lag = a["lag"]
    times = order(b)[2]
    elapsed = np.minimum(times[h, 1], 128) - lag
    label = a["branch"]
    y = (label[:, None] >= 3) & (((label[:, None] - 3) % 4) == np.arange(4))
    live = allowed(a)[rows]
    assert not y[~live].any()
    assert (elapsed > 0).all()
    for split in SPLITS:
        tr = b[split + "_tr"][:, h]
        for mode in MODES:
            base = design(a, mode)[rows]
            x = np.c_[base, lag / 128]
            grid = windows(mode)
            fits = []
            for left, right in itertools.pairwise(grid):
                exposure = live * (np.clip(elapsed - left, 0, right - left) / 64)[:, None]
                lab = y & ((elapsed > left) & (elapsed <= right))[:, None]
                fits.append(train(x, lab, exposure, tr, 36 if mode == "strong" else 8))
            out[split + "_" + mode] = np.stack(fits, 1)
            print(split, mode, torch.cuda.max_memory_allocated())
    np.savez(path("net"), **out)


if __name__ == "__main__":
    main()
