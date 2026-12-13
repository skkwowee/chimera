"""Development-only probability pooling, temperature and fold sensitivity."""

import argparse
import json
from itertools import product

import numpy as np
import pandas as pd
from blend14 import read
from features14 import HERE, OUT
from search14 import TASKS, scoring, target


def combine(pred, neural, trees, share, power):
    a = np.mean([pred[k] for k in neural], axis=0, dtype=float)
    b = np.mean([pred[k] for k in trees], axis=0, dtype=float)
    p = (share * a + (1 - share) * b) ** power
    return p / p.sum(1, keepdims=True)


def fold_loss(d, truth, idx):
    sub = d.iloc[idx].copy()
    sub = sub[truth[idx] >= 0]
    rounds = ["series", "demo", "round"]
    within = sub.groupby(rounds).seconds.transform("size")
    counts = sub.drop_duplicates(rounds).groupby("series").size()
    by_fold = sub.groupby("fold").series.transform("nunique")
    weight = (1 / (within * sub.series.map(counts) * by_fold)).to_numpy()
    fold = sub.fold.to_numpy()
    np.testing.assert_allclose(np.bincount(fold, weight), np.ones(8))
    pos = sub.index.to_numpy()
    classes = truth[pos]

    def measure(p):
        v = p[pos]
        error = ((v - np.eye(v.shape[1])[classes]) ** 2).sum(1)
        return np.bincount(fold, weight * error) / (2 if v.shape[1] == 2 else 1)

    return measure


def select(ranks, task):
    sub = ranks[ranks.task == task].sort_values("brier").name
    neural = sub[sub.str.endswith("-n3")]
    trees = sub[sub.str.startswith("tree-")]
    return (
        neural[~neural.str.split("-").str[0].duplicated()].head(5).tolist(),
        trees[~trees.str.split("-").str[1].duplicated()].head(3).tolist(),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--round", type=int)
    args = parser.parse_args()
    ranks = pd.read_csv(HERE / f"development/round{args.round}.csv" if args.round else OUT / "development.csv")
    d = pd.read_csv(OUT / "rows.csv")
    y = np.load(OUT / "labels.npy")
    idx = np.flatnonzero(d.fold >= 0)
    np.testing.assert_array_equal(idx, np.arange(len(idx)))
    settings = {}
    rows = []
    for task in TASKS:
        truth = target(d, y, task)
        measure = fold_loss(d, truth, idx)
        neural, trees = select(ranks, task)
        assert len(neural) == 5 and len(trees) == 3
        pred = {k: read(d, idx, k, task) for k in neural + trees}
        for v in pred.values():
            actual = scoring(d, truth, idx, v.astype(float)).groupby(level=0).mean()
            np.testing.assert_allclose(measure(v), actual, atol=1e-9)
        results = []
        for n, t, share, power in product([1, 3, 5], [1, 3], [0.25, 0.5, 0.75], [0.8, 0.9, 1.0, 1.1, 1.2, 1.3]):
            spec = dict(neural=neural[:n], trees=trees[:t], share=share, power=power)
            p = combine(pred, **spec)
            scores = measure(p)
            results.append((scores, spec))
            rows.append(dict(task=task, n=n, t=t, share=share, power=power, brier=scores.mean()))
        scores = np.array([x[0] for x in results])
        best = scores.mean(1).argmin()
        spec = results[best][1]
        # Sensitivity to omitting each development fold from grid selection.
        # Model rankings remain fixed, so this is not an independent validation.
        omit = (scores.sum(1, keepdims=True) - scores).argmin(0)
        sensitivity = scores[omit, np.arange(8)].mean()
        summary = dict(
            **spec,
            brier=float(scores[best].mean()),
            omit_fold_brier=float(sensitivity),
            unscaled=float(measure(combine(pred, **{**spec, "power": 1.0})).mean()),
        )
        print(task, summary)
        settings[task] = summary
    pd.DataFrame(rows).to_csv(OUT / "calibration.csv", index=False)
    (OUT / "pool.json").write_text(json.dumps(settings, indent=2) + "\n")


if __name__ == "__main__":
    main()
