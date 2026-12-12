"""Fit each calibrator on predictions that excluded both scoring and calibration events."""

import os
import time

import numpy as np
import pandas as pd
from report import blocks, events, load, root

out = root / "calibration"
out.mkdir(exist_ok=True)


def weights(d):
    w = 1 / (d.groupby(["event", "series"]).expanded.transform("size") * d.groupby("event").series.transform("nunique"))
    return (w / w.sum()).to_numpy()


def design(p, t, kind):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    z = np.log(p / (1 - p))
    x = [z]
    if kind != "scale":
        x.append(np.ones_like(z))
    if kind == "phase":
        x.extend([t, t * z])
    return np.stack(x, axis=1)


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -40, 40)))


def fit(d, kind):
    x = design(d.heads_960.to_numpy(), (d.seconds <= 10).to_numpy(), kind)
    y = d.expanded.to_numpy()
    w = weights(d)
    origin = np.zeros(x.shape[1])
    origin[0] = 1
    beta = origin.copy()
    for _ in range(40):
        p = sigmoid(x @ beta)
        grad = x.T @ (w * (p - y)) + 0.001 * (beta - origin)
        hess = (x.T * (w * p * (1 - p))) @ x + 0.001 * np.eye(len(beta))
        beta -= np.linalg.solve(hess, grad)
        if np.linalg.norm(grad) < 1e-9:
            break
    assert np.linalg.norm(grad) < 1e-7
    return beta


results = []
specs = ["scale", "affine", "phase"]
for b in range(len(blocks)):
    if time.time() >= int(os.environ.get("CHIMERA_DEADLINE", "1797093960")):
        raise SystemExit("cutoff")
    reference = pd.read_csv(root / f"predictions_{b}.csv.gz")
    folds = {}
    for i, e in enumerate(events):
        for j in range(i + 1, len(events)):
            f = load(b, f"{i}-{j}")
            assert set(f.event) == {e, events[j]}
            folds[i, j] = f[["event", "series", "expanded", "heads_960", "seconds"]]
    for i, e in enumerate(events + ["external"]):
        if e == "external":
            fit_data = reference[reference.event.isin(events)]
            test = reference[~reference.event.isin(events)].copy()
        else:
            fit_data = pd.concat(
                [folds[min(i, j), max(i, j)].query("event != @e") for j in range(len(events)) if i != j]
            )
            test = reference[reference.event == e].copy()
            assert fit_data.event.nunique() == 9 and fit_data.index.is_unique
        assert not set(test.event) & set(fit_data.event)
        assert not set(test.series) & set(fit_data.series)
        for key in specs:
            coef = fit(fit_data, key)
            test[key] = sigmoid(design(test.heads_960.to_numpy(), (test.seconds <= 10).to_numpy(), key) @ coef)
        for event, d in test.groupby("event"):
            w = weights(d)
            y = d.expanded.to_numpy()
            for model in ["heads_960", *specs]:
                p = d[model].to_numpy()
                brier = np.dot(w, (p - y) ** 2)
                ll = -np.dot(w, y * np.log(p) + (1 - y) * np.log1p(-p))
                ece = np.abs(np.bincount(np.minimum((10 * p).astype(int), 9), weights=w * (p - y))).sum()
                results.append([b, event, model, brier, ll, ece, np.dot(w, p - y)])
    print("verified", b, flush=True)
r = pd.DataFrame(results, columns=["block", "event", "model", "brier", "logloss", "ece", "bias"])
r.to_csv(out / "metrics.csv", index=False)
r["cohort"] = r.event.where(~r.event.isin(events), "archive")
table = r.groupby(["cohort", "model"])[["brier", "logloss", "ece", "bias"]].mean()
table.to_csv(out / "summary.csv")
print(table.round(6))
