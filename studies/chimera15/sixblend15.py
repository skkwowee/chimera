"""Fixed log-odds shifts with six training seeds, scored before and after composition."""

import numpy as np
import pandas as pd
from compare15 import evaluate
from compose15 import replace
from sequence15 import EPOCHS
from swing15 import DEST, load_forecasts


def main():
    from report14 import report

    d, y, orig = load_forecasts()
    ref = orig["candidate"]
    p = ref["endpoint"].astype(float)
    base = p[:, [0, 2]].sum(1) / p[:, :3].sum(1)
    ratio = ref["direction"].astype(float)
    ratio /= ratio.sum(1, keepdims=True)
    q = np.concatenate([np.load(DEST / f"{k}-17-1-1.npy") for k in ["rep", "seq"]])[:, EPOCHS.index(12)].mean(0)
    valid = y < 3
    rows = []
    forecasts = {}
    for fraction in (0, 0.25, 0.5, 0.75):
        a = (1 - fraction) * base + fraction * q
        for shift in (0, 0.1, 0.2):
            key = f"mix{fraction}_shift{shift}"
            b = a / (a + (1 - a) * np.exp(-shift))
            forecasts[key] = b[valid]
            u = replace(p, b)
            for direction in (0, 0.5):
                out = u.copy()
                pair = u[:, [0, 2]]
                out[:, [0, 2]] = (1 - direction) * pair + direction * pair.sum(1, keepdims=True) * ratio
                np.testing.assert_array_equal(out[:, 3:], p[:, 3:])
                np.testing.assert_allclose(out[:, :3].sum(1), p[:, :3].sum(1))
                report_table = report(d, y, ref, {**ref, "endpoint": out})["summary"]
                rows.append(report_table[report_table.task == "endpoint"].assign(recipe=key, direction=direction))
    result = pd.concat(rows, ignore_index=True).drop(columns="recommend")
    changes = evaluate(d[valid], (y[valid] != 1).astype(int), base[valid], forecasts)
    np.testing.assert_allclose(
        changes.query("recipe=='mix0.5_shift0'").brier.iloc[0], pd.read_csv(DEST / "seed_models.csv").brier.iloc[0]
    )
    for table, name in [(result, "six_endpoint"), (changes, "six_change")]:
        table.to_csv(DEST / f"{name}.csv", index=False)
        print(table.sort_values("gain", ascending=False).head(4).round(6).to_string(index=False))


if __name__ == "__main__":
    main()
