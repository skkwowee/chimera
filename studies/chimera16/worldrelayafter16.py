"""Measure the incremental value of predicting the aftermath of a kill."""

from pathlib import Path

import numpy as np
import pandas as pd
from worldrelaytrade16 import OUT, main


def run():
    rows = []
    old = pd.read_csv(Path(__file__).parent / "development/worldrelaytrade16_scores.csv")

    def evaluate(split, x, y, pred, wt, series, sample):
        names = ["direct", "aux", "original", "binary", "pooled", "other", "contrast"]
        loss = (pred[:, :, 0] - y) ** 2
        prior = old.query("split==@split and task=='winner'")
        np.testing.assert_allclose(
            [np.average(l, weights=wt) for l in loss[:3]], [*prior.reference, prior.brier.iloc[0]], atol=1e-6, rtol=0
        )
        for scope, mask in [
            ("all", np.ones(len(y), bool)),
            ("even", x[:, 0] == x[:, 3]),
            ("uneven", x[:, 0] != x[:, 3]),
        ]:
            weight = wt * mask
            den = np.bincount(series, weights=weight)[sample].sum(1)
            assert (den > 0).all()
            for test, ref in [(3, 0), (4, 3), (5, 4), (6, 5), (6, 3), (6, 0), (6, 2), (6, 1)]:
                delta = np.bincount(series, weights=weight * (loss[test] - loss[ref]))
                low, high = np.quantile(delta[sample].sum(1) / den, [0.025, 0.975])
                rows.append(
                    dict(
                        split=split,
                        scope=scope,
                        n=mask.sum(),
                        model=names[test],
                        ref=names[ref],
                        brier=np.average(loss[test], weights=weight),
                        reference=np.average(loss[ref], weights=weight),
                        delta=delta.sum() / weight.sum(),
                        low=low,
                        high=high,
                    )
                )
        print(split, rows[-24 + 3], flush=True)

    main(evaluate)
    pd.DataFrame(rows).to_csv(OUT / "worldrelayafter16_scores.csv", index=False)


if __name__ == "__main__":
    run()
