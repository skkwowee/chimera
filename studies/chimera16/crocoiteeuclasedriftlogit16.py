"""Direct round winner with fold-local regularized probability models at fixed delays."""

import numpy as np
import torch
from crocoiteeuclasedriftlive16 import SPLITS, gpu, load, models, store

TIMES = (96, 320)


def solve(b, split, x, keep, state):
    out = np.zeros(len(x))
    y = gpu(b["win"])
    design = gpu(np.c_[np.ones(len(x)), x])
    for start in range(0, len(b[split + "_tr"]), 8):
        m = gpu(b[split + "_tr"][start : start + 8] & keep)
        te = b[split + "_te"][start : start + 8]
        count = m.sum(1, keepdim=True)
        mean = m @ design / count
        scale = (m @ design.square() / count - mean.square()).clamp_min(0.0025)
        scale[:, 1 : state + 1] *= 35
        scale[:, state + 1 :] *= 300
        scale[:, 0] = 0
        w = torch.zeros_like(scale)
        for _ in range(18):
            p = torch.sigmoid(w @ design.T)
            grad = ((p - y) * m) @ design + scale * w
            hess = design.T @ ((p * (1 - p) * m)[:, :, None] * design) + torch.diag_embed(scale)
            step = torch.linalg.solve(hess, grad[:, :, None]).squeeze(2)
            w -= step
            if step.abs().max().item() < 1e-6:
                break
        assert step.abs().max().item() < 1e-5
        i, j = np.where(te)
        out[j] = torch.sigmoid(w @ design.T)[i, j].cpu().numpy()
    assert np.isfinite(out).all() and ((out >= 0) & (out <= 1)).all()
    return out


def main():
    b, _, _, _ = load()
    with np.load(store("data")) as f:
        f = dict(f)
    with np.load(store("clock")) as c:
        c = dict(c)
    with np.load(store("stream")) as d:
        d = dict(d)
    out = {}
    for delay in TIMES:
        k = str(delay) + "_"
        for name, s, extra in models(f, c, d, delay):
            if name not in ("hp", "flags", "stale", "react", "sight"):
                continue
            x = s if extra is None else np.c_[s, extra]
            for split in SPLITS:
                out[k + split + "_" + name] = solve(b, split, x, c[k + "live"], s.shape[1])
            print(delay, name)
    np.savez(store("logit"), **out)


if __name__ == "__main__":
    main()
