"""Assess sensitivity to averaging training runs and nearby checkpoints."""

from itertools import combinations

import numpy as np
import pandas as pd
from compare15 import data, evaluate
from sequence15 import EPOCHS
from swing15 import DEST, weights


def main():
    frame, y, base, valid = data()
    pred = np.concatenate([np.load(DEST / f"{key}-17-1-1.npy") for key in ["seq", "rep"]])[:, :, valid]
    assert pred.shape == (6, len(EPOCHS), len(frame)) and np.isfinite(pred).all()
    w = weights(frame)
    rows = []
    models = {}
    for epochs in [(12,), (8, 12, 16), (5, 8, 12, 16, 22)]:
        name = "_".join(map(str, epochs))
        q = pred[:, [EPOCHS.index(i) for i in epochs]].mean(1)
        for count in range(1, 7):
            subsets = np.array(list(combinations(range(6), count)))
            means = (base + q[subsets].mean(1)) / 2
            brier = (means - y) ** 2 @ w
            rows.append(
                dict(
                    epochs=name,
                    seeds=count,
                    subsets=len(brier),
                    minimum=brier.min(),
                    maximum=brier.max(),
                    mean=brier.mean(),
                    better=int((brier < w @ ((y - base) ** 2)).sum()),
                )
            )
        models[name] = means[0]
    metrics = evaluate(frame, y, base, models)
    table = pd.DataFrame(rows)
    np.testing.assert_allclose(metrics.brier, table.loc[table.seeds == 6, "mean"])
    # Independent verification of the average squared error across all seed subsets.
    for _, group in table.groupby("epochs"):
        full = group.iloc[-1]["mean"]
        spread = group.iloc[0]["mean"] - full
        np.testing.assert_allclose(group["mean"], full + spread * (6 - group.seeds) / (5 * group.seeds), atol=1e-12)
    metrics.to_csv(DEST / "seed_models.csv", index=False)
    table.to_csv(DEST / "seeds.csv", index=False)
    print(metrics.round(6).to_string(index=False))
    print(table.head(6).round(6).to_string(index=False))


if __name__ == "__main__":
    main()
