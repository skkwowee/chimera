"""Direct signed next-kill regression, round-weighted with fold-specific variance penalties."""

import numpy as np
import torch
from crocoiteeuclasehingeduel16 import gpu
from crocoiteeuclaseoxfordpool16 import data, folds, pairs, pool, pop, read, store, weave


def ridge(x, y, tr, te, penalty):
    X = gpu(np.c_[np.ones(len(y)), x])
    Y = gpu(y)
    out = []
    for left in range(0, len(tr), 12):
        w = gpu(tr[left : left + 12])
        norm = w / w.sum(1, keepdims=True)
        reg = (norm @ X.square() - (norm @ X).square()).clamp_min(0.0025) * penalty
        reg[:, 0] = 0
        lhs = X.T @ (w[:, :, None] * X) + torch.diag_embed(reg)
        rhs = (w * Y) @ X
        out.append(torch.linalg.solve(lhs, rhs[:, :, None])[:, :, 0].cpu().numpy())
    coef = np.vstack(out)[te]
    return coef[:, 0] + (coef[:, 1:] * x).sum(1)


def main():
    b, *_ = data()
    a = read("data", weave)
    f = read("field", pop)
    e, rev, *_ = pairs(a)
    r = a["r"]
    y = np.where(a["yes"], np.where(a["actor"] < 5, 1.0, -1.0), 0.0)
    early = a["dt"] <= 32
    out = {}
    for tag, x in pool(a, f, e, rev):
        if tag not in ["base", "now", "motion", "cover", "cue", "wrong", "lag"]:
            continue
        for k, tr, te in folds(b, a["src"]):
            m = tr / np.bincount(r)[r]
            m *= 500 / m.sum(1, keepdims=True)
            out[k + tag] = ridge(x, y, m, te, 25)
            if tag in ["motion", "cover"]:
                out[k + tag + "weak"] = ridge(x, y, m, te, 3)
                out[k + tag + "strong"] = ridge(x, y, m, te, 100)
                out[k + tag + "early"] = ridge(x, y * early, m, te, 25)
                out[k + tag + "late"] = ridge(x, y * ~early, m, te, 25)
                np.testing.assert_allclose(out[k + tag], out[k + tag + "early"] + out[k + tag + "late"], atol=1e-7)
        print(tag, flush=True)
    np.savez(store("margin"), **out)


if __name__ == "__main__":
    main()
