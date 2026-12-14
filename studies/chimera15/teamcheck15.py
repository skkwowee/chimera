"""Check robustness of the exploratory late round-win checkpoint."""

import numpy as np
import pandas as pd
from checksides15 import compare
from sequence15 import EPOCHS
from swing15 import DEST, load_forecasts


def audit(prefix, stages, seeds):
    from report14 import report

    d, y, m = load_forecasts()
    ref = m["candidate"]
    name = f"{prefix}win-17-teams"
    pred = np.load(DEST / f"{name}.npy")
    assert pred.shape == (len(seeds), len(stages), len(d))
    rows = []
    for epoch in [e for e in stages if e >= 12]:
        a = pred[:, stages.index(epoch)]
        for label, q in [("ensemble", a.mean(0)), *zip(seeds, a, strict=True)]:
            p = 0.75 * ref["win"] + 0.25 * np.column_stack([1 - q, q])
            result = report(d, y, ref, {**ref, "win": p})["summary"].set_index("task").loc["win"]
            rows.append(
                dict(
                    epoch=epoch,
                    seed=label,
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
    original = pd.read_csv(DEST / f"{prefix}sides.csv").query("recipe==@name and epoch>=12 and share==0.25")
    np.testing.assert_allclose(table.query("seed=='ensemble'").brier, original.brier)
    table.to_csv(DEST / f"{prefix}win_seeds.csv", index=False)
    print(table.query("epoch==22").round(6).to_string(index=False))


if __name__ == "__main__":
    compare("diff", 6, {"direction": 22, "win": 5}, "alternate")
    audit("diff", EPOCHS, (315, 415, 515))
