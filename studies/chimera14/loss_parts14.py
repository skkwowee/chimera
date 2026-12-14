"""Decompose five-way development Brier by orthogonal contrasts and score conditional tasks."""

import argparse
import json

import numpy as np
import pandas as pd
from blend14 import read
from calibrate14 import combine
from features14 import HERE, OUT
from search14 import branches, split


def parts(p, y):
    # Each row sums to zero. Unit-length orthogonal contrasts span the simplex tangent space.
    basis = np.array([[2, 2, 2, -3, -3], [0, 0, 0, -1, 1], [1, -2, 1, 0, 0], [-1, 0, 1, 0, 0]], float)
    basis /= np.linalg.norm(basis, axis=1, keepdims=True)
    np.testing.assert_allclose(basis @ basis.T, np.eye(4), atol=1e-12)
    err = p - np.eye(5)[y]
    terms = (err @ basis.T) ** 2
    np.testing.assert_allclose(terms.sum(1), (err**2).sum(1), atol=1e-10)
    return terms


def average(d, values):
    frame = pd.DataFrame(values, index=d.index)
    return frame.groupby([d.series, d.demo, d["round"]]).mean().groupby(level=0).mean().mean().values


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--round", type=int, default=12)
    stage = parser.parse_args().round
    pool = f"pool{stage}"
    output = "loss_parts.csv" if stage == 12 else f"loss_parts{stage}.csv"
    d = pd.read_csv(OUT / "rows.csv")
    idx = np.flatnonzero(d.fold >= 0)
    np.testing.assert_array_equal(idx, np.arange(len(idx)))
    y = np.load(OUT / "labels.npy")
    specs = json.loads((HERE / f"development/{pool}.json").read_text())
    estimates = {}
    for task in ("endpoint", "direction"):
        s = specs[task]
        preds = {k: read(d, idx, k, task) for k in s["neural"] + s["trees"]}
        estimates[task] = combine(preds, **{k: s[k] for k in ("neural", "trees", "share", "power")})
    with np.load("outputs/chimera13/held.npz") as z:
        route = z["endpoint"].astype(float)
    prior = np.full_like(route, np.nan)
    for fold in range(8):
        tr, te = split(d, fold)
        prior[te] = np.bincount(y[tr], minlength=5) / len(tr)
    frame = d.iloc[idx]
    y = y[idx]
    rows = []
    names = ["end", "winner", "swing", "direction"]
    for name, p in [("frequency", prior), ("route", route), (pool, estimates["endpoint"])]:
        np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
        terms = average(frame, parts(p, y))
        (accuracy,) = average(frame, p.argmax(1) == y)
        rows.append(
            dict(
                model=name,
                task="five_way",
                windows=len(idx),
                brier=terms.sum(),
                accuracy=accuracy,
                **dict(zip(names, terms, strict=True)),
            )
        )
        end = p[:, 3:].sum(1)
        swing = p[:, 0] + p[:, 2]
        probs = [end, p[:, 4] / end, swing / p[:, :3].sum(1), p[:, 2] / swing]
        for k, label, prob in zip(names, branches(y), probs, strict=True):
            take = label >= 0
            for model, v in [(name, prob)] + (
                [("specialist", estimates["direction"][:, 1])] if k == "direction" and name == pool else []
            ):
                brier, acc = average(frame[take], np.column_stack([(v - label) ** 2, (v > 0.5) == label])[take])
                extra = {}
                if k == "swing":
                    called = v > 0.5
                    actual = label == 1
                    tp, rate, base = average(frame[take], np.column_stack([called & actual, called, actual])[take])
                    extra = dict(
                        recall=tp / base, precision=tp / rate if rate else np.nan, called=rate, prevalence=base
                    )
                rows.append(dict(model=model, task=k, windows=take.sum(), brier=brier, accuracy=acc, **extra))
    table = pd.DataFrame(rows)
    for task, model, sub in [("endpoint", pool, "five_way"), ("direction", "specialist", "direction")]:
        np.testing.assert_allclose(
            table.loc[(table.model == model) & (table.task == sub), "brier"].item(), specs[task]["brier"]
        )
    print(table.to_string(index=False))
    table.to_csv(OUT / output, index=False)


if __name__ == "__main__":
    main()
