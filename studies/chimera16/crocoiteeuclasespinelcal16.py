"""Fit logit recalibration inside each outer fold using nested predictions.
Compare all pairs to the highest ranked pair per landmark or round."""

import numpy as np
from crocoiteeuclasespinelnest16 import ANGLE, OUT, SPLITS, load
from crocoiteeuclasespinelnest16 import FILE as NEST
from crocoiteeuclasespinelrepair16 import FILE as NET
from scipy.special import expit, logit

FILE = OUT / "crocoiteeuclasespinelcal-local.npz"


def fit(p, y, penalty=10.0):
    x = np.c_[np.ones(len(p)), logit(p.clip(1e-9, 1 - 1e-9)) + 3]
    base = x[:, 1] - 3
    beta = np.zeros(2)
    for _ in range(25):
        q = expit(base + x @ beta)
        g = x.T @ (q - y) + penalty * beta
        h = x.T @ ((q * (1 - q))[:, None] * x) + penalty * np.eye(2)
        step = np.linalg.solve(h, g)
        beta -= step
        if abs(step).max() < 1e-7:
            break
    assert np.isfinite(beta).all() and beta[1] > -1
    return beta


def predict(p, beta):
    v = logit(p.astype(float).clip(1e-9, 1 - 1e-9))
    return np.where(p > 0, expit(v + beta[0] + (v + 3) * beta[1]), 0)


def main():
    b, z, d, _ = load()
    r = z["r"][b["s"]]
    out = {}
    with np.load(NEST) as a, np.load(NET) as net, np.load(ANGLE) as f:
        y = f["delayed"].reshape(len(r), 50)
        eligible = f["eligible"].reshape(len(r), 50)
        for split in SPLITS:
            key = split + "_"
            raw = net[key + "delayed_aux"].reshape(len(r), 50)
            out[key + "raw"] = raw
            nested = a[split].reshape(-1, 50)
            pos = 0
            for tr, te in zip(b[key + "tr"], b[key + "te"], strict=True):
                p = nested[pos : pos + tr.sum()].astype(float)
                pos += tr.sum()
                live = eligible[tr]
                assert not p[~live].any()
                u = np.flatnonzero(live.any(1))
                best = p.argmax(1)
                peak = p.max(1)
                order = u[np.lexsort((u, -peak[u], r[tr][u]))]
                high = order[np.unique(r[tr][order], return_index=True)[1]]
                for name, select in [("pairs", live), ("top", (u, best[u])), ("round", (high, best[high]))]:
                    beta = fit(p[select], y[tr][select])
                    k = key + name
                    if k not in out:
                        out[k] = np.full_like(raw, np.nan, dtype=float)
                    out[k][te] = predict(raw[te], beta)
            assert pos == len(nested)
            print(split, flush=True)
    assert all(np.isfinite(v).all() for v in out.values())
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
