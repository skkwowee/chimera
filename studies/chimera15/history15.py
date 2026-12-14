"""Matched development contrasts at a fixed checkpoint and blend weight."""

import numpy as np
import pandas as pd
from compare15 import data, evaluate
from sequence15 import EPOCHS
from swing15 import DEST


def blend(name, valid, base):
    a = np.load(DEST / f"{name}.npy")
    assert a.shape == (3, len(EPOCHS), len(valid)) and np.isfinite(a).all()
    return (base + a[:, EPOCHS.index(12), valid].mean(0)) / 2


def main():
    frame, y, base, valid = data()
    reference = pd.read_csv(DEST / "replicate.csv").set_index("recipe")
    assert len(reference) == 97 and reference.index.is_unique and np.isfinite(reference.to_numpy()).all()
    models = {f"rep-{n}-{i}-1": blend(f"rep-{n}-{i}-1", valid, base) for n in [1, 5, 9, 17] for i in [0, 1]}
    results = evaluate(frame, y, base, models)
    for row in results.itertuples():
        np.testing.assert_allclose(row.brier, reference.loc[row.recipe + "-12-0.5", "brier"])
    contrasts = []
    for n in [1, 5, 9, 17]:
        controls = [f"rep-{n}-0-1"]
        if n > 1:
            controls.append("rep-1-1-1")
        for name in controls:
            key = f"rep-{n}-1-1"
            test = evaluate(frame, y, models[name], {key: models[key]})
            test["control"] = name
            contrasts.append(test)
    paired = pd.concat(contrasts, ignore_index=True)[["recipe", "control", "gain", "lower", "upper", "improved"]]
    for name, table in [("history", results), ("paired", paired)]:
        table.to_csv(DEST / f"{name}.csv", index=False)
        print(table.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
