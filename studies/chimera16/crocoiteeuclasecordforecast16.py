"""Fold-local multi-output ridge on GPU with direct winner and tactical horizon targets."""

import numpy as np
import torch
from crocoiteeuclasebowrelay16 import SPLITS, gpu
from crocoiteeuclasecordhorizon16 import load, store

MODES = {
    "state": [],
    "geometry": ["geometry"],
    "early": ["geometry", "early"],
    "recent": ["geometry", "recent"],
    "wrong": ["geometry", "wrong"],
    "prior": ["geometry", "prior"],
    "both": ["geometry", "early", "recent"],
}


def design(f, name):
    return np.column_stack([f["state"], *[f[k] for k in MODES[name]]])


def fit(b, split, x, y, keep, nstate):
    out = np.zeros_like(y)
    for i in range(0, len(b[split + "_tr"]), 8):
        tr = b[split + "_tr"][i : i + 8] & keep
        te = b[split + "_te"][i : i + 8]
        assert not (tr & te).any()
        m = gpu(tr)
        count = m.sum(1, keepdim=True)
        mx = m @ x / count
        my = m @ gpu(y) / count
        gram = x.T @ (m[:, :, None] * x) - count[:, :, None] * mx[:, :, None] * mx[:, None, :]
        rhs = x.T @ (m[:, :, None] * gpu(y)) - count[:, :, None] * mx[:, :, None] * my[:, None, :]
        scale = (gram.diagonal(dim1=1, dim2=2) / count).clamp_min(0.0025)
        scale[:, :nstate] *= 250
        scale[:, nstate:] *= 2000
        w = torch.linalg.solve(gram + torch.diag_embed(scale), rhs)
        pred = x @ w + my[:, None] - (mx[:, None, :] @ w)
        ii, jj = np.where(te)
        out[jj] = pred[ii, jj].cpu().numpy()
    assert np.isfinite(out).all()
    return out


def main():
    b, _, _, _ = load()
    with np.load(store("horizon")) as f:
        f = dict(f)
    y = f["net"]
    target = np.c_[b["win"], y, y > 0, y < 0].astype(float)
    out = {}
    for name in MODES:
        x = gpu(design(f, name))
        for split in SPLITS:
            out[split + "_" + name] = fit(b, split, x, target, f["keep"], f["state"].shape[1])
        print(name)
    np.savez(store("forecast"), **out)


if __name__ == "__main__":
    main()
