"""Verify scaled readout replication against both raw and bias-adjusted control."""

import numpy as np
import pandas as pd
from rate15 import RATES
from sequence15 import EPOCHS
from sides15 import metrics
from sklearn.metrics import roc_auc_score
from swing15 import DEST, load_forecasts, weights


def main():
    from report14 import report
    from search14 import target

    d, y, m = load_forecasts()
    ref = m["candidate"]
    rows = []
    for task, shift in [("direction", 0.15), ("win", 0.1)]:
        t = target(d, y, task)
        valid = t >= 0
        w = weights(d[valid])
        base = ref[task][:, 1].astype(float)
        for epoch in [8, 12]:
            for model in RATES:
                key = f"rate{task}-17-{model}"
                q = np.load(DEST / f"{key}.npy")[:, EPOCHS.index(epoch)]
                sd = w @ q[:, valid].std(0)
                p = 0.75 * base + 0.25 * q.mean(0)

                def offset(a, s=shift, key=task):
                    b = a / (a + (1 - a) * np.exp(-s))
                    return {**ref, key: np.column_stack([1 - b, b])}

                a, b = offset(base), offset(p)
                rec = report(d, y, a, b)["summary"].set_index("task").loc[task]
                auc = roc_auc_score(t[valid], p[valid], sample_weight=w)
                control_auc = roc_auc_score(t[valid], base[valid], sample_weight=w)
                stats = metrics(d[valid], t[valid], b[task][valid, 1])
                np.testing.assert_allclose(stats["brier"], rec.candidate)
                rows.append(
                    dict(
                        task=task,
                        epoch=epoch,
                        model=model,
                        sd=sd,
                        shift=shift,
                        auc=auc,
                        auc_gain=auc - control_auc,
                        **stats,
                        gain=rec.gain,
                        lower=rec.lower,
                        upper=rec.upper,
                        improved=rec.improved,
                    )
                )
    result = pd.DataFrame(rows)
    result.to_csv(DEST / "ratebias.csv", index=False)
    print(
        result[["task", "epoch", "model", "sd", "auc_gain", "gain", "lower", "upper", "improved"]]
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
