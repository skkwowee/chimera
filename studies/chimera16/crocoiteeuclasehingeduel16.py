"""Orient each unordered encounter T against CT and learn conversion within training folds."""

import numpy as np
import torch
from crocoiteeuclaseglintrate16 import OUT, gpu
from crocoiteeuclaseglintroll16 import SPLITS, G, V, data, load
from scipy.special import expit

T = np.flatnonzero(G < 5)
R = G[T] * 5 + V[T] % 5
assert np.array_equal(G[T], V[R]) and np.array_equal(V[T], G[R])
INDEX = np.zeros(50, int)
INDEX[T] = INDEX[R] = np.arange(25)


def store(k):
    return OUT / ("crocoiteeuclasehinge" + k + "-local.npz")


def labels(f):
    r, j = np.where(f["y"] & f["keep"][:, None])
    return r, INDEX[j], G[j] < 5


def fit(x, y, tr, penalty):

    x = gpu(np.c_[np.ones(len(x)), x])
    y = gpu(y)
    scores = []
    for start in range(0, len(tr), 8):
        m = gpu(tr[start : start + 8])
        n = m.sum(1, keepdim=True)
        scale = (m @ x.square() / n - (m @ x / n).square()).clamp_min(0.0025)
        scale[:, 0] = 0
        scale[:, 1:] *= penalty

        w = torch.zeros_like(scale)
        for _ in range(25):
            p = torch.sigmoid(w @ x.T)
            grad = ((p - y) * m) @ x + scale * w
            h = x.T @ ((p * (1 - p) * m)[:, :, None] * x) + torch.diag_embed(scale)
            step = torch.linalg.solve(h, grad[:, :, None])[:, :, 0]
            w -= step
            if step.abs().max().item() < 1e-6:
                break
        assert step.abs().max().item() < 1e-5
        scores.append(w.cpu().numpy())
    return np.vstack(scores)


def predict(b, f, x, split, penalty):
    r, j, y = labels(f)
    w = fit(x[r, j], y, b[split + "_tr"][:, r], penalty)
    h = w[b[split + "_te"].argmax(0)]
    return expit(h[:, :1] + np.einsum("ijk,ik->ij", x, h[:, 1:]))


def contrasts(f):
    def dif(k, cols):
        h = f[k]
        return h[:, T][:, :, cols] - h[:, R][:, :, cols]

    base = dif("state", [2, 4, 5, 6, 7])
    own = dif("action", list(range(8)))
    wrong = dif("wrong", list(range(8)))
    damage = dif("edge", [0, 1, 4, 6])
    vision = dif("geometry", [1, 2, 3, 5])
    motion = dif("motion", [0, 2, 4])
    sense = dif("sense", [0, 2, 4, 6, 8, 10, 12, 14])
    support = dif("aimhelp", [0])
    yield "base", base
    yield "wrong", np.dstack([base, wrong])
    yield "action", np.dstack([base, own])
    yield "damage", np.dstack([base, own, damage])
    yield "vision", np.dstack([base, own, damage, vision])
    yield "motion", np.dstack([base, own, damage, vision, motion])
    yield "sense", np.dstack([base, own, damage, vision, motion, sense])
    full = np.dstack([base, own, damage, vision, motion, sense, support])
    yield "full", full
    yield "react", np.dstack([full, dif("react", list(range(11)))])
    others = own.reshape(len(own), 5, 5, 8).sum((1, 2))[:, None, :] / 5 - own
    yield "team", np.dstack([full, others])
    yield "noSound", np.dstack([base, own[:, :, [2, 3, 6, 7]], damage[:, :, :2], vision, motion, sense, support])


def main():
    b, _, _, _ = load()
    f = data()
    out = {}
    for name, x in contrasts(f):
        for split in SPLITS:
            out[split + "_" + name] = predict(b, f, x, split, 60)
            if name == "full":
                for penalty in (10, 250):
                    out[split + "_" + name + str(penalty)] = predict(b, f, x, split, penalty)
        print(name)
    np.savez(store("duel"), **out)


if __name__ == "__main__":
    main()
