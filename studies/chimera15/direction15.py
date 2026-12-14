"""Compare ranking with fixed calibration shifts for direction given a change."""

import numpy as np
import pandas as pd
from sequence15 import EPOCHS
from sides15 import metrics
from sklearn.metrics import roc_auc_score
from swing15 import DEST, load_forecasts, weights


def main():
    from report14 import report

    d, y, m = load_forecasts()
    ref = m["candidate"]
    p = ref["direction"][:, 1].astype(float)
    valid = np.isin(y, [0, 2])
    truth = (y[valid] == 2).astype(int)
    frame = d[valid]
    w = weights(frame)
    rows = []
    for epoch in (8, 12):
        variants = {"pool18": p}
        for key in ["scaled", "norm"]:
            a = np.load(DEST / f"{key}direction-17-all.npy")
            variants[key] = 0.75 * p + 0.25 * a[:, EPOCHS.index(epoch)].mean(0)
        variants["both"] = (variants["scaled"] + variants["norm"]) / 2
        for name, q in variants.items():
            auc = roc_auc_score(truth, q[valid], sample_weight=w)
            for shift in [0, 0.1, 0.15]:
                z = q / (q + (1 - q) * np.exp(-shift))
                np.testing.assert_allclose(roc_auc_score(truth, z[valid], sample_weight=w), auc)

                def shifted(x, offset=shift):
                    return x / (x + (1 - x) * np.exp(-offset))

                b = shifted(p)
                control = {**ref, "direction": np.column_stack([1 - b, b])}
                model = {**ref, "direction": np.column_stack([1 - z, z])}
                tab = report(d, y, control, model)["summary"].set_index("task").loc["direction"]
                stats = metrics(frame, truth, z[valid])
                np.testing.assert_allclose(stats["brier"], tab.candidate)
                rows.append(
                    dict(
                        epoch=epoch,
                        recipe=name,
                        shift=shift,
                        auc=auc,
                        **stats,
                        matched_gain=tab.gain,
                        lower=tab.lower,
                        upper=tab.upper,
                        improved=tab.improved,
                    )
                )
    table = pd.DataFrame(rows)
    table.to_csv(DEST / "direction.csv", index=False)
    print(table.query("epoch==12").round(5).to_string(index=False))


if __name__ == "__main__":
    main()
