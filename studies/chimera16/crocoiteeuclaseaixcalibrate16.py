"""Nested development calibration of two-second teammate death risk after nonlethal hits."""

import numpy as np
import pandas as pd
from crocoiteeuclaseaixrescue16 import OUT, compare, fit, folds, main
from scipy.special import expit, logit


def calibrate(x, y, w, te, series, p):
    groups = np.unique(series, return_inverse=True)[1]
    inner = np.random.default_rng(713).permutation(groups.max() + 1)[groups] % 4
    # For each outer split, inner predictions exclude the scored series and all outer holdouts.
    m, n = w.shape
    scores = np.zeros((m, n))
    for part in range(4):
        h = np.flatnonzero(inner == part)
        train = w * (inner != part)
        assert not train[:, h].any()
        design = np.tile(x[h], (m, 1))
        scores[:, h] = fit(x, y, train, np.repeat(np.arange(m), len(h)), predict=design).reshape(m, -1)
    z = logit(scores.clip(1e-5, 1 - 1e-5))
    beta = np.tile([0.0, 1.0], (m, 1))
    design = np.stack([np.ones_like(z), z], 2)
    prior = 4 * np.eye(2)
    for _ in range(20):
        q = expit((design * beta[:, None]).sum(2))
        grad = (design * (w * (q - y))[:, :, None]).sum(1) + (beta - [0, 1]) @ prior
        hess = design.transpose(0, 2, 1) @ (design * (w * q * (1 - q))[:, :, None]) + prior
        step = np.linalg.solve(hess, grad[:, :, None])[:, :, 0]
        beta -= step
        if abs(step).max() < 1e-7:
            break
    assert abs(step).max() < 1e-6
    print("median intercept slope", np.median(beta, axis=0))
    return expit(beta[te, 0] + beta[te, 1] * logit(p.clip(1e-5, 1 - 1e-5)))


def audit(b, d, src, n, a, i, j, live, motion, pooled):
    r = a["r"][i]
    tick = a["tick"][i]
    delay = a["lost"][i, j]
    y = delay <= 128
    earliest = np.full(r.max() + 1, 10**9)
    np.minimum.at(earliest, r, tick)
    first = tick == earliest[r]
    x = np.c_[motion, pooled]
    index = dict(zip(n["r"], src, strict=True))
    rows = []
    alerts = []
    for k, tr, te in folds(b, np.array([index[rid] for rid in r])):
        assert not tr[te, np.arange(len(i))].any()
        w = tr.astype("f") / np.bincount(r)[r].astype("f")
        p = fit(x, y, w, te)
        pred = dict(raw=p, nested=calibrate(x, y, w, te, d.iloc[r].series.to_numpy(), p))
        vals = {tag: np.c_[(v - y) ** 2, -np.log(np.where(y, v, 1 - v).clip(1e-8))] for tag, v in pred.items()}
        for scope, take in dict(all=i >= 0, first=first).items():
            compare(rows, d, r, take, 0, scope, k[:-1], vals, [("nested", "raw")], ["brier", "log"])
            for tag, v in pred.items():
                for cut in (0, 0.1, 0.2, 0.3, 0.5):
                    flag = take & (v >= cut)
                    hit = flag & y
                    if not flag.any():
                        continue
                    alerts.append(
                        dict(
                            split=k[:-1],
                            scope=scope,
                            model=tag,
                            cut=cut,
                            eligible=take.sum(),
                            deaths=y[take].sum(),
                            alerts=flag.sum(),
                            hits=hit.sum(),
                            mean=v[flag].mean(),
                            observed=y[flag].mean(),
                            median_ticks=np.median(delay[hit]) if hit.any() else np.nan,
                        )
                    )
    for name, records in [("calibrate", rows), ("calrates", alerts)]:
        pd.DataFrame(records).to_csv(OUT / ("crocoiteeuclaseaix" + name + ".csv"), index=False, float_format="%.10f")


if __name__ == "__main__":
    main(audit)
