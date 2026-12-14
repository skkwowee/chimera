"""Reconstruct fixed blends from seed predictions and verify aggregate scores."""

import numpy as np
import pandas as pd
from sequence15 import EPOCHS
from swing15 import DEST, load_forecasts


def compare(prefix="", settings=5):
    from report14 import report

    d, y, m = load_forecasts()
    ref = m["candidate"]
    table = pd.read_csv(DEST / f"{prefix}sides.csv")
    assert (
        len(table) == 2 + 2 * settings * len(EPOCHS) * 3
        and not table.duplicated(["task", "recipe", "epoch", "share"]).any()
    )
    rows = []
    for task in ["direction", "win"]:
        candidates = table.query("task==@task and epoch==12 and share==0.25")
        assert len(candidates) == settings
        for row in candidates.itertuples():
            a = np.load(DEST / f"{row.recipe}.npy")
            assert a.shape == (3, len(EPOCHS), len(d)) and np.isfinite(a).all()
            q = a[:, EPOCHS.index(12)].mean(0)
            forecasts = {**ref, task: 0.75 * ref[task] + 0.25 * np.column_stack([1 - q, q])}
            result = report(d, y, ref, forecasts)["summary"].set_index("task").loc[task]
            np.testing.assert_allclose(
                [row.brier, row.accuracy, row.logloss],
                [result.candidate, result.candidate_accuracy, result.candidate_logloss],
                atol=1e-7,
            )
            rows.append(
                dict(
                    task=task,
                    recipe=row.recipe,
                    brier=row.brier,
                    accuracy=row.accuracy,
                    logloss=row.logloss,
                    bias=row.bias,
                    gain=result.gain,
                    lower=result.lower,
                    upper=result.upper,
                    improved=result.improved,
                )
            )
    paired = pd.DataFrame(rows)
    paired.to_csv(DEST / f"{prefix}sides_paired.csv", index=False)
    print(paired[["recipe", "gain", "lower", "upper", "improved"]].round(6).to_string(index=False))
    print(table.sort_values("brier").groupby("task").head(3).round(6).to_string(index=False))


if __name__ == "__main__":
    compare()
