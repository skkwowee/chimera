"""Independent sign fits on disjoint windows with varying ridge penalties for added features."""

import numpy as np
import pandas as pd
from crocoiteeuclasecordvalue16 import OUT, SPLITS, load, score, store, units


def fit(x, y, tr, te, state, penalty):
    x = x.astype(float)
    dest = np.zeros_like(y, dtype=float)
    # Pool sufficient statistics by exact training membership.
    keys, blocks = np.unique(tr.T, axis=0, return_inverse=True)
    stats = []
    for j in range(len(keys)):
        ix = blocks == j
        z = np.c_[np.ones(ix.sum()), x[ix]]
        stats.append(z.T @ np.c_[z, y[ix]])
    stats = np.stack(stats)
    n = x.shape[1]
    for included, test in zip(keys.T, te, strict=True):
        joint = stats[included].sum(0)
        m = joint[0, 0]
        center = joint[0, 1:] / m
        gram = joint[1:, 1:] - joint[1:, :1] * center
        scale = np.maximum(np.diag(gram[:, :n]) / m, 0.0025) * np.where(np.arange(n) < state, 250, penalty)
        beta = np.linalg.solve(gram[:, :n] + np.diag(scale), gram[:, n:])
        dest[test] = center[n:] + (x[test] - center[:n]) @ beta
    return dest


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    with np.load(store("horizon")) as f:
        f = dict(f)
    keep = f["keep"]
    groups = units(dict(r=ids), r, dict(all=keep))
    rows = []
    net = f["net"]
    target = np.c_[net, np.diff(net, axis=1), net[:, 3] - net[:, 0]]
    labels = ["0-1.5", "0-3", "0-5", "0-10", "1.5-3", "3-5", "5-10", "1.5-10"]
    y = np.c_[target > 0, target < 0, target].astype(float)
    for split in SPLITS:
        vals = {}
        for name, cols, penalty in (
            ("state", [], 2000),
            ("geometry", ["geometry"], 2000),
            ("both", ["geometry", "early", "recent"], 2000),
            ("mid", ["geometry", "early", "recent"], 8000),
            ("high", ["geometry", "early", "recent"], 32000),
            ("weak", ["geometry", "early", "recent"], 500),
            ("geomhigh", ["geometry"], 32000),
        ):
            x = np.column_stack([f["state"], *[f[c] for c in cols]])
            p = fit(x, y, b[split + "_tr"] & keep, b[split + "_te"], f["state"].shape[1], penalty)
            up, down, delta = np.split(p, 3, 1)
            law = np.stack([down, 1 - up - down, up], 2).clip(0, 1)
            law /= law.sum(2, keepdims=True)
            vals[name] = (law[:, :, 2] - law[:, :, 0] - np.sign(target)) ** 2
        for refname in ("state", "geometry", "both"):
            score(rows, d, groups, split, "window", vals, labels, refname)
        print(split)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasecordshrink.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
