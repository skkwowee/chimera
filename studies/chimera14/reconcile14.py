"""Evaluate how reallocating swing mass changes the five-way development forecast."""

import json

import numpy as np
import pandas as pd
from blend14 import read
from calibrate14 import combine
from features14 import HERE, OUT
from search14 import scoring, target


def redistribute(p, direction, weight):
    assert 0 <= weight <= 1 and p.shape == (len(direction), 5) and direction.shape[1] == 2
    result = p.copy()
    mass = p[:, [0, 2]].sum(1, keepdims=True)
    result[:, [0, 2]] = (1 - weight) * p[:, [0, 2]] + weight * mass * direction
    np.testing.assert_allclose(result.sum(1), 1, atol=1e-6)
    np.testing.assert_array_equal(result[:, [1, 3, 4]], p[:, [1, 3, 4]])
    return result


def original(d, idx):
    selected = json.loads((HERE / "development/pool6.json").read_text())
    result = {}
    for task in ["endpoint", "direction"]:
        spec = selected[task]
        predictions = {k: read(d, idx, k, task) for k in spec["neural"] + spec["trees"]}
        result[task] = combine(predictions, **{k: spec[k] for k in ["neural", "trees", "power", "share"]})
    return result


def unseen(d, idx):
    result = {task: np.full((len(idx), n), np.nan) for task, n in [("endpoint", 5), ("direction", 2)]}
    for fold in range(8):
        with np.load(OUT / f"unseen6/fold{fold}.npz") as z:
            np.testing.assert_array_equal(z["te"], np.flatnonzero(d.fold == fold))
            for task in result:
                result[task][z["te"]] = z["candidate_" + task]
    return result


def main():
    d = pd.read_csv(OUT / "rows.csv")
    idx = np.flatnonzero(d.fold >= 0)
    y = np.load(OUT / "labels.npy")
    rows = []
    for sample, forecast in [("ordinary", original(d, idx)), ("exclude_teams", unseen(d, idx))]:
        for w in [0, 0.25, 0.5, 0.75, 1]:
            p = redistribute(forecast["endpoint"], forecast["direction"], w)
            q = p[:, [0, 2]] / p[:, [0, 2]].sum(1, keepdims=True)
            full = scoring(d, y, idx, p)
            conditional = scoring(d, target(d, y, "direction"), idx, q)
            if w == 0:
                baseline = full
                expected = 0.33938229152887345 if sample == "ordinary" else 0.34910687963556963
                np.testing.assert_allclose(baseline.mean(), expected)
            if w == 1:
                np.testing.assert_allclose(q, forecast["direction"], atol=1e-8)
            diff = baseline - full
            rows.append(
                dict(
                    split=sample,
                    weight=w,
                    endpoint=full.mean(),
                    direction=conditional.mean(),
                    endpoint_gain=diff.mean(),
                    improved=int((diff > 0).sum()),
                )
            )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "reconcile6.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
