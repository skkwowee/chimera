"""Development sensitivity of frozen side forecasts to fixed log-odds offsets."""

import numpy as np
import pandas as pd
from sides15 import metrics
from swing15 import DEST, load_forecasts


def main():
    from report14 import report
    from search14 import target

    d, y, m = load_forecasts()
    ref = m["candidate"]
    rows = []
    for task in ["direction", "win"]:
        p = ref[task][:, 1].astype(float)
        t = target(d, y, task)
        valid = t >= 0
        for shift in [-0.1, 0, 0.05, 0.1, 0.15, 0.2, 0.25]:
            q = p / (p + (1 - p) * np.exp(-shift))
            candidate = ref if shift == 0 else {**ref, task: np.column_stack([1 - q, q])}
            result = report(d, y, ref, candidate)["summary"].set_index("task").loc[task]
            summary = metrics(d[valid], t[valid], q[valid])
            np.testing.assert_allclose(summary["brier"], result.candidate)
            rows.append(
                dict(
                    task=task,
                    shift=shift,
                    **summary,
                    gain=result.gain,
                    lower=result.lower,
                    upper=result.upper,
                    improved=result.improved,
                )
            )
    table = pd.DataFrame(rows)
    table.to_csv(DEST / "sidebias.csv", index=False)
    print(table.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
