"""Score joint rotations against independent forecasts with identical marginals."""

import numpy as np
import pandas as pd
from forkmix16 import inputs
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, score, weights
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from splitjoint16 import ACTIVE, STATES, targets


def factor(p):
    p = p / p.sum(1, keepdims=True)
    independent = np.ones_like(p)
    for i in range(5):
        m = p @ np.eye(3)[STATES[:, i]]
        independent *= m[:, STATES[:, i]]
    np.testing.assert_allclose(independent.sum(1), 1, atol=1e-7)
    np.testing.assert_allclose(independent @ ACTIVE, p @ ACTIVE, atol=1e-7)
    return independent


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    ix, x = inputs(d, h)
    y = targets(ix)
    win = d.win.to_numpy()[ix]
    test = ix[ix < len(dev)]
    n = len(test)
    ok = np.flatnonzero(y[:n] >= 0)
    cnt = ACTIVE.reshape(-1, 2, 5).sum(2)
    same = cnt.max(1) >= 2
    both = cnt.min(1) > 0
    features = np.c_[cnt, cnt >= 2, both, cnt.sum(1) == 0]
    _, classes = np.unique(cnt, axis=0, return_inverse=True)
    rows = []
    for split in ("teams", "maps"):
        p = dict(np.load(OUT / f"splitjoint-{split}-local.npz"))
        p["product"] = factor(p["joint"])
        np.testing.assert_allclose(factor(p["independent"]), p["independent"], atol=1e-6)
        value = np.full((n, len(STATES)), np.nan)
        base = x["both"]
        for _, _, tr, te in folds(d, split == "maps"):
            a = np.flatnonzero(np.isin(ix, tr) & (y >= 0))
            b = np.flatnonzero(np.isin(ix, te))
            if not len(b):
                continue
            reg = LogisticRegression(C=0.15, max_iter=500).fit(np.c_[base[a], features[y[a]]], win[a])
            w = reg.coef_[0]
            value[b] = expit((base[b] @ w[: base.shape[1]] + reg.intercept_)[:, None] + features @ w[base.shape[1] :])
        ref = np.load(OUT / f"forkmix-{split}-local.npz")["both"]
        for control in ("independent", "constant", "rotated", "product"):
            for task in ("joint", "counts", "same", "opposite", "win"):
                if task == "win":
                    f = dev
                    u = ref
                    v = ref.copy()
                    v[test] = (ref[test] + 0.5 * ((p["joint"] - p[control]) * value).sum(1)).clip(0, 1)
                    t = f.win.to_numpy()
                else:
                    f = dev.iloc[test[ok]]
                    u, v, t = p[control][ok], p["joint"][ok], np.eye(243)[y[ok]]
                    if task != "joint":
                        z = {"counts": np.eye(classes.max() + 1)[classes], "same": same, "opposite": both}[task]
                        u, v, t = u @ z, v @ z, t @ z
                weight = weights(f)
                a, b = (u - t) ** 2, (v - t) ** 2
                if a.ndim == 2:
                    a, b = a.sum(1), b.sum(1)
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        control=control,
                        n=len(f),
                        baseline=weight @ a,
                        brier=weight @ b,
                        ece=score(v, t, weight)["ece"] if v.ndim == 1 else None,
                        **interval(f, weight, a - b),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "splitscore.csv", index=False)


if __name__ == "__main__":
    main()
