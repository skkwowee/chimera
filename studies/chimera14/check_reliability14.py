"""Verify descriptive metrics on both development partitions, with no confirmation access."""

import numpy as np
import pandas as pd
from features14 import HERE, OUT
from reconcile14 import original, unseen
from reliability14 import reliability, weights


def main():
    d = pd.read_csv(OUT / "rows.csv")
    idx = np.flatnonzero(d.fold >= 0)
    np.testing.assert_array_equal(idx, np.arange(len(idx)))
    y = np.load(OUT / "labels.npy")[idx]
    with np.load("outputs/chimera13/held.npz") as z:
        p = z["endpoint"].astype(float)
    ordinary = {"endpoint": p, "direction": p[:, [0, 2]] / p[:, [0, 2]].sum(1, keepdims=True)}
    blocked = {k: np.full_like(v, np.nan) for k, v in ordinary.items()}
    for fold in range(8):
        with np.load(OUT / f"unseen18/fold{fold}.npz") as z:
            np.testing.assert_array_equal(z["te"], np.flatnonzero(d.fold == fold))
            for task in blocked:
                blocked[task][z["te"]] = z["control_" + task]
    ref = pd.read_csv(HERE / "development/loss_parts18.csv").set_index(["task", "model"])
    excluded = pd.read_csv(HERE / "development/unseen18.csv").set_index("task")
    groups = []
    for label, control, model in [
        ("ordinary", ordinary, original(d, idx, 18)),
        ("excluded", blocked, unseen(d, idx, 18)),
    ]:
        result = reliability(d.iloc[idx], y, control, model)
        table = result["reliability"]
        for row in table.itertuples():
            if label == "ordinary":
                key = "route" if row.model == "control" else ("specialist" if row.task == "direction" else "pool18")
                for field in (
                    ["brier", "accuracy", "precision", "recall"] if row.task == "swing" else ["brier", "accuracy"]
                ):
                    np.testing.assert_allclose(getattr(row, field), ref.loc[(row.task, key), field], atol=1e-7)
            elif row.task == "direction":
                np.testing.assert_allclose(row.brier, excluded.loc["direction", row.model])
            b = result["bins"]
            subset = b[(b.task == row.task) & (b.model == row.model)]
            np.testing.assert_allclose(subset.weight.sum(), 1)
            np.testing.assert_allclose(subset.weight @ subset.observed, row.prevalence)
            assert subset.windows.sum() == row.windows
        groups.append(table.assign(split=label))
    example = pd.DataFrame(dict(series=[0, 0, 0, 1], demo=0, round=[1, 1, 2, 1]))
    np.testing.assert_allclose(weights(example), [0.125, 0.125, 0.25, 0.5])
    table = pd.concat(groups)
    table.to_csv(OUT / "reliability18.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
