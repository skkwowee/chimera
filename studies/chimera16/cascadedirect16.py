"""Directly predict a casualty outside the pair in the same horizon.

Contrast the staged estimate with strict direct pooled, graph and
nonlinear fits. Binary log loss training splits soft ties into weighted
observations. Treat the staged/direct mean as a fixed diagnostic blend.
"""

import numpy as np
import pandas as pd
from cascadefit16 import labels
from cascadepath16 import conditional, design
from commitstrict16 import compare
from costgrid16 import read
from edgepick16 import read as board
from exactbridge16 import partners
from history16 import OUT, development, load_forecasts
from scipy.special import logit
from sklearn.ensemble import HistGradientBoostingClassifier


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    t = read()
    r = t["r"]
    z, _ = board()
    np.testing.assert_array_equal(r, z["r"])
    y = labels(t)[0]["any"][:, 0]
    forms = design(d, h, z)
    with np.load(OUT / "cascadefit-odds-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        pred = {"staged": f["full_any"][:, 0]}
    base = forms["base"]
    graph = np.c_[base, forms["live"]]
    pred.update({k: np.full(len(r), np.nan) for k in ["pool", "graph", "trees"]})
    for it, (a, b) in enumerate(partners(d, r, n, "both", True)):
        for key, x in [("pool", base), ("graph", graph)]:
            pred[key][b] = conditional(x[a], y[a, None], x[b], np.array([logit(y[a].mean())]))[:, 0]
        idx = np.r_[np.flatnonzero(a & (y > 0)), np.flatnonzero(a & (y < 1))]
        w = np.r_[y[a & (y > 0)], 1 - y[a & (y < 1)]]
        assert np.isclose(w.sum(), a.sum())
        label = np.arange(len(idx)) < np.sum(a & (y > 0))
        fit = HistGradientBoostingClassifier(
            max_iter=52,
            max_leaf_nodes=9,
            max_bins=64,
            learning_rate=0.08,
            l2_regularization=3,
            min_samples_leaf=60,
            random_state=16,
            early_stopping=False,
        ).fit(graph[idx], label, sample_weight=w)
        pred["trees"][b] = fit.predict_proba(graph[b])[:, 1]
        if it % 20 == 0:
            print(it, flush=True)
    pred["blend"] = (pred["trees"] + pred["staged"]) / 2
    assert np.isfinite(list(pred.values())).all()
    np.savez(OUT / "cascadedirect-local.npz", r=r, **pred)
    rows = []
    for pool, mask in dict(all=r >= 0, core=r < n, extra=r >= n).items():
        frame = d.iloc[r[mask]]
        w = np.ones(len(frame)) / len(frame)
        for key, ref in [
            ("staged", "pool"),
            ("staged", "graph"),
            ("staged", "trees"),
            ("blend", "trees"),
            ("blend", "staged"),
        ]:
            old, new = [(pred[k][mask] - y[mask]) ** 2 for k in (ref, key)]
            rows.append(
                dict(
                    pool=pool,
                    model=key,
                    ref=ref,
                    observed=w @ y[mask],
                    forecast=w @ pred[key][mask],
                    base=w @ old,
                    brier=w @ new,
                    gain=w @ (old - new),
                    **compare(frame, old - new, w),
                )
            )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "cascadedirect.csv", index=False)
    print(df.head().iloc[:, :9].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
