"""Shared inputs, separate GPU ridge logits for survival, help, trades and outcome."""

import numpy as np
import torch
from crocoiteeuclasehingeduel16 import gpu
from crocoiteeuclasequiverhp16 import SPLITS
from crocoiteeuclasequiverland16 import panel, store
from scipy.special import expit

NAMES = ["win", "lost", "retaliate", "finish", "counter", "help", "trade"]


def targets(a, win):
    k = np.arange(len(win))
    v, g = a["v"], a["g"]
    loss = a["lost"][k, v]
    other = a["lost"][k, g]
    return (
        np.c_[
            win == (v < 5),
            loss <= 64,
            other <= 64,
            a["follow"] <= 64,
            a["counter"] <= 64,
            (a["aid"] < loss) & (a["aid"] <= 128),
            a["trade"],
        ]
        * 1.0
    )


def fit(x, y, tr, pen):
    x = gpu(np.c_[np.ones(len(x)), x])
    y = gpu(y.T)
    weights = []
    for low in range(0, len(tr), 4):
        m = gpu(tr[low : low + 4])
        n = m.sum(1, keepdim=True)
        ridge = (m @ x.square() / n - (m @ x / n).square()).clamp_min(0.0025) * pen
        ridge[:, 0] = 0
        ridge = ridge[:, None].expand(-1, len(y), -1).flatten(0, 1)
        w = torch.zeros_like(ridge)
        mask = m.repeat_interleave(len(y), dim=0)
        truth = y.repeat(len(m), 1)
        for _ in range(30):
            p = torch.sigmoid(w @ x.T)
            grad = ((p - truth) * mask) @ x + ridge * w
            h = (x.float().T @ ((p * (1 - p) * mask).float()[:, :, None] * x.float())).double() + torch.diag_embed(
                ridge
            )
            step = torch.linalg.solve(h, grad[:, :, None])[:, :, 0]
            w -= step
            if step.abs().max().item() < 1e-6:
                break
        assert step.abs().max().item() < 1e-5
        weights.append(w.cpu().numpy().reshape(len(m), len(y), -1))
    return np.vstack(weights)


def designs(f):
    p = np.c_[f["roster"], f["travel"]]
    m = np.c_[p, f["motion"]]
    v = np.c_[m, f["vision"]]
    h = np.c_[v, f["cover"]]
    team = np.c_[h, f["team"]]
    return dict(
        lean=f["lean"],
        base=f["base"],
        roster=f["roster"],
        range=p,
        motion=m,
        lag=np.c_[m, f["lag"]],
        swap=np.c_[m, f["swap"]],
        vision=v,
        cover=h,
        other=np.c_[v, f["other"]],
        prior=np.c_[v, f["prior"]],
        team=team,
        action=np.c_[team, f["action"]],
        fake=np.c_[team, f["fake"]],
        turn=np.c_[h, f["turn"]],
    )


def main():
    b, z, d, q, base, keep, site, plant = panel()
    with np.load(store("land")) as a, np.load(store("field")) as f:
        i = q[a["i"]]
        y = targets(a, b["win"][i])
        out = dict(y=y)
        for tag, x in designs(f).items():
            for split in SPLITS:
                k = split + "_"
                p = np.zeros_like(y)
                for lag in (0, 16, 32):
                    at = a["lag"] == lag
                    tr = b[k + "tr"][:, i[at]]
                    te = b[k + "te"][:, i[at]].argmax(0)
                    w = fit(x[at], y[at], tr, 85)[te]
                    p[at] = expit(w[:, :, 0] + np.einsum("ik,ijk->ij", x[at], w[:, :, 1:]))
                out[k + tag] = p
            print(tag, flush=True)
        np.savez(store("net"), **out)


if __name__ == "__main__":
    main()
