"""Alternative timing hypotheses. Fit on positives within training folds.
At prediction the split changes while the incidence estimate stays fixed."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import units
from crocoiteeuclaseclockrates16 import (
    CAL,
    FILE,
    OLD,
    OUT,
    PAIR,
    PAIRS,
    POOL,
    development,
    g,
    groups,
    predictions,
    sample,
    score,
)
from crocoiteeuclaseclocksplit16 import share
from scipy.special import expit


def design(a, mode):
    focus = a["focus"]
    sight = a["support"]
    ready = a["loaded_ally"][:, :, None] * np.exp(-np.maximum(a["wait_ally"][:, :, None] - 16 * np.arange(4), 0) / 10)
    peak = focus.max(1)
    armed = (focus * ready).max(1)
    count = sight.sum(1)
    incoming = a["incoming_focus"]
    back = a["return_focus"]
    features = np.stack([peak, peak**4, armed, count, incoming, back], 2)
    if mode == "instant":
        features = features[:, :1]
    if mode == "ally":
        features = features[:, :, :4]
    if mode == "thin":
        features = features[:, :, :1]
    return np.c_[np.ones(len(peak)), features.reshape(len(peak), -1)]


def estimate(x, train, test, y):
    out = np.zeros(len(x))
    ridge = 2 * np.eye(x.shape[1])
    ridge[0, 0] = 0.01
    for tr, te in zip(train, test, strict=True):
        k = tr & (y.sum(1) > 0)
        xx = x[k]
        b = np.zeros(x.shape[1])
        for _ in range(12):
            p = expit(xx @ b)
            h = (xx.T * (p * (1 - p))) @ xx + ridge
            delta = np.linalg.solve(h, xx.T @ (p - y[k, 1]) + ridge @ b)
            b -= delta
            if np.max(abs(delta)) < 1e-7:
                break
        out[te] = expit(x[te] @ b)
    return out


def main():
    rows = []
    z = sample()
    d = development()[0]
    with (
        np.load(FILE) as f,
        np.load(PAIRS) as a,
        np.load(PAIR) as p,
        np.load(OLD) as old,
        np.load(POOL) as b,
        np.load(CAL) as cal,
    ):
        plan = groups(a, z)
        q = a["q"]
        i = a["s"][q]
        y = f["y"][:, :, :, 0].sum(1)
        known = y.sum(1) > 0
        hidden = ~a["support"][:, :, 0].any(1)
        positive = units(
            dict(r=z["r"][a["s"]]), q, dict(positive=known, hidden=known & hidden, visible=known & ~hidden)
        )
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            pp = predictions(a, f, p, b, old, cal, split)
            r = {k: share(pp[k].sum(1)) for k in ("history", "balanced", "pool", "still", "mute")}
            for mode in ("thin", "instant", "ally", "all"):
                r[mode] = estimate(design(a, mode), tr[:, i], te[:, i], y)
            r["blend"] = (r["all"] + r["history"]) / 2
            anchor = pp["flat"].sum((1, 2))
            costs = {k: np.c_[(v * anchor - y[:, 1]) ** 2, ((1 - v) * anchor - y[:, 0]) ** 2] for k, v in r.items()}
            risk = {k: ((v - y[:, 1]) ** 2)[:, None] for k, v in r.items()}
            for ref in ("history", "all"):
                score(rows, d, plan, split, "fixed_incidence", costs, ["late", "early"], ref)
                score(rows, d, positive, split, "given_hit", risk, ["brier"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseclockrace.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
