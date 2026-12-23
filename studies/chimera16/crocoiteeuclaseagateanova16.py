"""Separate additive casualty effects from interactions at fixed team counts."""

import numpy as np
import pandas as pd
from crocoiteeuclaseagateprice16 import BITS, GROUP, MASK, OUT, SPLITS, fit, load, losses, m, score, terms
from crocoiteeuclaseagaterange16 import FILE as RANGE


def additive(n, mask, v, size, count):
    key = n * 36 + GROUP[mask]
    idx = key.max() + 1
    denom = np.bincount(key)
    out = np.zeros_like(v, dtype=float)
    for j in range(10):
        side = j // 5
        k = count[:, side]
        h = size[n, side]
        # Covariance eigenvalue on the side-centered indicator subspace.
        eigen = k * (h - k) / (h * (h - 1)).clip(1)
        selected = BITS[mask, j] > 0
        rows = np.flatnonzero(selected & (eigen > 0))
        weight = (denom[key[rows]] * eigen[rows])[:, None]
        sums = np.stack([np.bincount(key[selected], weights=x[selected], minlength=idx) for x in v.T], 1)
        out[rows] += sums[key[rows]] / weight
    residual = v - out
    for j in range(10):
        selected = BITS[mask, j] > 0
        assert np.abs(np.bincount(key[selected], weights=residual[selected, 0])).max() < 1e-4
    return out


def main():
    b, z, d, plan = load()
    with np.load(MASK) as a:
        n, mask = a["n"], a["m"]
    ids = np.arange(len(b["win"]))
    target = b["y"].any(2) @ (1 << np.arange(10))
    obs = np.searchsorted(n * 1024 + mask, ids * 1024 + target)
    count = BITS[mask].reshape(-1, 2, 5).sum(2)
    size = b["alive"].reshape(-1, 2, 5).sum(2)
    c = terms(size[n], count, b["state"][n, 0], "count")
    with np.load(RANGE) as f:
        local = f["broad"][:, 3:4].astype(float)
    linear = additive(n, mask, local, size, count)
    residual = local - linear
    print(np.mean(local**2), np.mean(residual**2), np.mean(linear * residual))
    rows = []
    with np.load(MASK) as a:
        for split in SPLITS:
            w = a[split + "_instant"]
            val = {}
            for name, x in dict(
                base=local[:, :0], joint=local, linear=linear, residual=residual, separate=np.c_[linear, residual]
            ).items():
                pred = fit(b, split, x, obs, np.zeros((len(ids), 0)))
                logit = pred[n, 0] + np.einsum("ij,ij->i", c, pred[n, 1 : 1 + c.shape[1]])
                if x.shape[1]:
                    logit += np.einsum("ij,ij->i", x, pred[n, 1 + c.shape[1] :])
                val[name] = losses(b["win"], np.bincount(n, weights=m.expit(logit) * w, minlength=len(ids)))
            for ref in ("base", "joint", "linear"):
                score(rows, d, {"all": plan["all"]}, split, "local", val, ["win", "log"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseagateanova.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
