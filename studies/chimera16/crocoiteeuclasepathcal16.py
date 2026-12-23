"""Calibration of the blended actor forecast at all and invisible clocks."""

import numpy as np
import pandas as pd
from crocoiteeuclasepathpool16 import ACTOR, FILE, OUT, connect
from sklearn.metrics import average_precision_score


def main():
    rows = []
    with np.load(FILE) as a, np.load(ACTOR) as b:
        k, flip, aggregate = connect(a, b)
        q = b["q"]
        y = b["y"][:, 9]
        for split in ("strict", "teams", "maps"):
            p = a[split + "_full"][:, 0]
            pair = aggregate((p + p[flip]) / 2)
            actor = b[split + "_full"][:, 9]
            for mode, risk in dict(
                pair=pair, actor=actor, blend=0.5 * (actor + pair), no_path=b[split + "_none"][:, 9]
            ).items():
                for scope, mask in dict(all=q >= 0, blind=b["blind"]).items():
                    w = 1 / np.bincount(q[mask])[q[mask]]
                    w /= w.sum()
                    pred, truth = risk[mask], y[mask]
                    bins = np.minimum((pred * 10).astype(int), 9)
                    error = np.abs(np.bincount(bins, weights=w * (pred - truth))).sum()
                    rows.append(
                        dict(
                            split=split,
                            mode=mode,
                            scope=scope,
                            n=mask.sum(),
                            forecast=w @ pred,
                            observed=w @ truth,
                            brier=w @ (pred - truth) ** 2,
                            ece10=error,
                            ap=average_precision_score(truth, pred, sample_weight=w),
                        )
                    )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasepathcal.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
