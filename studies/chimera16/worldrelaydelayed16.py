"""Re-score opening alerts by who actually meets and fit delayed windows separately."""

import numpy as np
import pandas as pd
from worldrelaycrossing16 import OUT, evaluate


def audit(d, lag, c):
    overlap = d.opening_overlap_label.to_numpy()
    out = {}
    for name, left, right in [("immediate", 0, 64), ("second", 64, 128), ("third", 128, 192), ("later", 192, 10**12)]:
        mask = c & (lag > left) & (lag <= right)
        for count, key in enumerate(["neither", "one", "both"]):
            out[name + "_" + key] = sum(mask & (overlap == count))
        out[name + "_ambiguous"] = sum(mask & (overlap < 0))
    assert sum(out.values()) == sum(c & (lag <= 10**12))
    return out


def run():
    results = []
    for left, right in [(16, 64), (65, 192), (16, 192)]:
        df = evaluate(window=(left, right), audit=audit)
        if right == 64:
            original = pd.read_csv(OUT / "worldrelaycrossing16_scores.csv")
            pd.testing.assert_frame_equal(df[original.columns], original, atol=1e-7, check_dtype=False)
        delayed = df.second_both + df.third_both
        if left == 65:
            np.testing.assert_array_equal(delayed, df.hits)
        print(left, right)
        print(
            df[(df.divisor == 6)][
                [
                    "split",
                    "model",
                    "calls",
                    "expected",
                    "hits",
                    "missed",
                    "lead",
                    "brier",
                    "brier_low",
                    "brier_high",
                    "low",
                    "high",
                ]
            ].to_string(index=False)
        )
        print(
            df[(df.split == "series") & (df.model == "forward") & (df.divisor == 6)]
            .iloc[:, -16:]
            .to_string(index=False)
        )
        results.append(df.assign(start=left, end=right))
    pd.concat(results).to_csv(OUT / "worldrelaydelayed16_scores.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
