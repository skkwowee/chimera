"""Fit clock calibration and round regressions on out-of-series training forecasts only."""

import numpy as np
import torch
from crocoiteeuclaseavignonnet16 import cache, data, folds, read, targets, weave
from scipy.special import logit


def regression(x, test, y, w, te, penalty):
    def gpu(u):
        return torch.as_tensor(u, device="cuda", dtype=torch.float64)

    result = np.zeros(len(y))
    for start in range(0, len(w), 10):
        m = gpu(w[start : start + 10])
        n = len(m)
        X = gpu(x[start : start + n])
        mean = (m[:, None] @ X) / 500
        std = ((m[:, None] @ X.square()) / 500 - mean.square()).clamp_min(0.001).sqrt()
        X = ((X - mean) / std).clamp(-7, 7)
        X = torch.nn.functional.pad(X, (1, 0), value=1.0)
        eye = torch.eye(X.shape[2], dtype=X.dtype, device=X.device) * penalty
        eye[0, 0] = 0
        beta = torch.zeros((n, X.shape[2], 1), device=X.device, dtype=X.dtype)
        Y = gpu(y)
        for _ in range(25):
            p = (X @ beta).squeeze(2).sigmoid()
            grad = X.transpose(1, 2) @ ((p - Y) * m)[:, :, None] + eye @ beta
            hess = X.transpose(1, 2) @ ((p * (1 - p) * m)[:, :, None] * X) + eye
            step = torch.linalg.solve(hess, grad)
            beta -= step
            if step.abs().max().item() < 1e-7:
                break
        assert step.abs().max().item() < 1e-5
        idx = np.flatnonzero((te >= start) & (te < start + n))
        local = te[idx] - start
        z = ((gpu(test[idx]) - mean[local, 0]) / std[local, 0]).clamp(-7, 7)
        result[idx] = ((beta[local, 1:, 0] * z).sum(1) + beta[local, 0, 0]).sigmoid().cpu().numpy()
    return result


def main():
    b, *_ = data()
    a = read("data", weave)
    inner = read("nested", cache)
    r = a["r"]
    y = targets(a)
    x = a["rich"]
    out = {}
    for k, tr, te in folds(b, a["src"]):
        w = tr / np.bincount(r)[r]
        w *= 500 / w.sum(1, keepdims=True)
        train = inner[k + "inner"]
        test = inner[k + "outer"]
        out[k + "raw"] = test[:, :1]
        for tag, idx in [("scale", [0]), ("clock", [0, 1, 2]), ("joint", list(range(8)))]:
            reg = 0.5 if tag == "scale" else 5
            p = regression(
                logit(train[:, :, idx].clip(0.0001, 0.9999)),
                logit(test[:, idx].clip(0.0001, 0.9999)),
                y[:, 0],
                w,
                te,
                reg,
            )
            out[k + tag] = p[:, None]

        def features(p):
            return np.stack([p[..., 3] - p[..., 4], p[..., 0], p[..., 1], p[..., 5], p[..., 7]], -1)

        for tag, m in [("direct", 0), ("margin", 1), ("tactical", 5)]:
            X = np.concatenate([np.broadcast_to(x, (*tr.shape, x.shape[1])), features(train)[:, :, :m]], 2)
            Z = np.c_[x, features(test)[:, :m]]
            out[k + "win" + tag] = regression(X, Z, y[:, -1], w, te, 3)
        print(k, flush=True)
    np.savez(cache("stack"), **out)


if __name__ == "__main__":
    main()
