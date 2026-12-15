"""Retrospective calibration and discrimination of standalone ten-player forecasts."""

import sys

import numpy as np
import pandas as pd
from actor15 import MODES
from sklearn.metrics import roc_auc_score
from swing15 import DEST, load_forecasts, weights
from timingcal15 import decompose
from transitions15 import targets


def main(test=False, prefix="actor"):
    from features14 import development

    d, y, _ = load_forecasts()
    f, h, r, labels = development()
    np.testing.assert_array_equal(labels[: len(d)], y)
    states = targets(f, h, r)[0][: len(d), :, 1]
    mask = (h[: len(d), -1, :, 5] > 0).all(1) & (states > 0).any(1)
    assert mask.sum() == 4732
    rows = []
    names = ["equal-partial-partial", f"{prefix}-exchange"]
    for mode in ["aligned"] if test else MODES[1:]:
        names.extend([f"{prefix}-{mode}", f"{prefix}-swap-{mode}"])
    for name in names:
        q = np.load(DEST / f"{name}.npy")
        np.testing.assert_allclose(q.sum(-1), 1, atol=1e-5)
        for task in ["direction", "change"]:
            use = mask & (y != 1) if task == "direction" else mask
            w = weights(d[use])
            truth = (y[use] == 2 if task == "direction" else y[use] != 1).astype(int)
            a = q[:, use].mean(0)
            p = a[:, 2] / a[:, [0, 2]].sum(1) if task == "direction" else 1 - a[:, 1]
            rows.append(
                dict(
                    recipe=name,
                    task=task,
                    windows=len(p),
                    mean=w @ p,
                    rate=w @ truth,
                    spread=np.sqrt(w @ (p - w @ p) ** 2),
                    auc=roc_auc_score(truth, p, sample_weight=w),
                    **decompose(truth, w, p),
                )
            )
    out = pd.DataFrame(rows)
    print(out.round(5).to_string(index=False))
    if not test:
        out.to_csv(DEST / f"{prefix}_calibration.csv", index=False)


if __name__ == "__main__":
    main("--test" in sys.argv)
