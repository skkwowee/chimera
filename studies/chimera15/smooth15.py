"""Check whether averaging neighboring side forecast checkpoints reduces variation."""

import numpy as np
import pandas as pd
from extend15 import STEPS
from swing15 import DEST, load_forecasts


def main():
    from report14 import report

    d, y, m = load_forecasts()
    ref = m["candidate"]
    rows = []
    for task in ["win", "direction"]:
        for kind in ["teams", "ordinary"]:
            a = np.load(DEST / f"long{task}-17-{kind}.npy")
            assert a.shape == (6, len(STEPS), len(d)) and np.isfinite(a).all()
            for stages in [(22,), (20, 22, 24), (12, 16, 20, 22, 24), (5, 12, 16, 20, 22, 24, 28, 32, 40, 48)]:
                pred = a[:, [STEPS.index(i) for i in stages]].mean(1)
                p = pred.mean(0)
                mixed = {**ref, task: 0.75 * ref[task] + 0.25 * np.column_stack([1 - p, p])}
                result = report(d, y, ref, mixed)["summary"].set_index("task").loc[task]
                eligible = np.isin(y, [0, 2]) if task == "direction" else np.ones(len(d), bool)
                rows.append(
                    dict(
                        task=task,
                        model=kind,
                        epochs="_".join(map(str, stages)),
                        mean_seed_sd=pred[:, eligible].std(0).mean(),
                        brier=result.candidate,
                        accuracy=result.candidate_accuracy,
                        logloss=result.candidate_logloss,
                        gain=result.gain,
                        lower=result.lower,
                        upper=result.upper,
                        improved=result.improved,
                    )
                )
    table = pd.DataFrame(rows)
    fixed = pd.read_csv(DEST / "longsides_paired.csv").set_index("recipe")
    for row in table[table.epochs == "22"].itertuples():
        np.testing.assert_allclose(row.gain, fixed.loc[f"long{row.task}-17-{row.model}", "gain"])
    table.to_csv(DEST / "smooth.csv", index=False)
    print(
        table[["task", "model", "epochs", "mean_seed_sd", "gain", "lower", "upper", "improved"]]
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
