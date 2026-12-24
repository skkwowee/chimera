"""Condition on a unique opening, then integrate over both directions of every pair."""

import numpy as np
import torch
from crocoiteeuclasehingeduel16 import gpu
from crocoiteeuclaserelayweight16 import SPLITS, panel
from crocoiteeuclasespurfield16 import relay, store


def solve(x, mask, y, tr):
    d = x.shape[2]
    reg = torch.eye(d, dtype=x.dtype, device=x.device) * 12
    w = gpu(np.zeros((len(tr), d, 1)))
    train = gpu(tr)[:, :, None]
    flat = x.flatten(0, 1)
    for _ in range(20):
        logits = (flat @ w).reshape(len(tr), len(x), x.shape[1])
        p = torch.softmax(logits.masked_fill(~mask, -torch.inf), 2)
        grad = flat.T @ ((p - y) * train).flatten(1).unsqueeze(2) + reg @ w
        weighted = x.float() * (p * train).float().unsqueeze(3)
        mu = weighted.sum(2)
        h = (flat.float().T @ weighted.flatten(1, 2) - mu.transpose(1, 2) @ mu).double() + reg
        step = torch.linalg.solve(h, grad)
        w -= step
        if step.abs().max().item() < 1e-6:
            break
    assert step.abs().max().item() < 1e-5
    return w[:, :, 0].cpu().numpy()


def options(f):
    x = f["base"]
    d = np.c_[x, f["distance"]]
    m = np.c_[d, f["move"]]
    v = np.c_[m, f["view"]]
    full = np.c_[v, f["backup"], f["attack"]]
    return dict(
        base=x,
        range=d,
        motion=m,
        view=v,
        lag=np.c_[m, f["lag"]],
        swap=np.c_[m, f["swap"]],
        support=full,
        action=np.c_[full, f["act"]],
        wrong=np.c_[full, f["fake"]],
    )


def main():
    b, z, d, q, base, keep, site, plant = panel()
    with np.load(relay("grid")) as n, np.load(store("data")) as a, np.load(store("field")) as f:
        src = q[n["i"]]
        i, j = f["i"], f["j"]
        take = np.where(a["kill"] > 0)[0]
        chosen = a["g"][take] * 5 + a["v"][take] % 5
        legal = np.full((len(src), 50), -1)
        legal[i, j] = np.arange(len(i))
        index = legal[take]
        assert (index[np.arange(len(take)), chosen] >= 0).all()
        mask = gpu(index >= 0).bool()
        y = gpu(chosen[:, None] == np.arange(50))
        out = {}
        for name, x in options(dict(f)).items():
            train = gpu(x[index.clip(0)])
            for split in SPLITS:
                k = split + "_"
                tr = b[k + "tr"][:, src[take]]
                te = b[k + "te"][:, src].argmax(0)
                w = np.vstack([solve(train, mask, y, t) for t in np.array_split(tr, (len(tr) + 3) // 4)])
                score = np.einsum("ij,ij->i", x, w[te[i]])
                p = np.exp(score)
                p /= np.bincount(i, weights=p)[i]
                np.testing.assert_allclose(np.bincount(i, weights=p), 1)
                out[k + name] = p
            print(name)
    np.savez(store("choice"), **out)


if __name__ == "__main__":
    main()
