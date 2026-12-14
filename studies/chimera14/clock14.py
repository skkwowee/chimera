"""Development sensitivity to observation time and weighting on team-excluded forecasts."""

import numpy as np
import pandas as pd
from features14 import HERE, OUT
from search14 import TASKS, target
from six14 import load_forecasts


def main():
    d, y, pred = load_forecasts()
    reference = pd.read_csv(HERE / "development/unseen18.csv").set_index("task")
    rows = []
    for task in TASKS:
        truth = target(d, y, task)
        valid = truth >= 0
        frame = d[valid].copy()
        for model, forecasts in pred.items():
            p = forecasts[task][valid]
            error = p - np.eye(p.shape[1])[truth[valid]]
            frame[model] = np.square(error).sum(1) / (1 if task == "endpoint" else 2)
        groups = {
            "all": frame,
            "before30": frame[frame.seconds < 30],
            "30to59": frame[frame.seconds.between(30, 59)],
            "60to89": frame[frame.seconds.between(60, 89)],
            "90plus": frame[frame.seconds >= 90],
        }
        assert sum(map(len, groups.values())) == 2 * len(frame)
        for period, part in groups.items():
            windows = part[["control", "candidate"]]
            rounds = part.groupby(["series", "demo", "round"])[["control", "candidate"]].mean()
            series = rounds.groupby(level=0).mean()
            score = series.mean()
            gain = score.control - score.candidate
            if period == "all":
                np.testing.assert_allclose(score, reference.loc[task, ["control", "candidate"]].to_numpy(float))
            rows.append(
                dict(
                    task=task,
                    period=period,
                    windows=len(part),
                    rounds=len(rounds),
                    series=len(series),
                    control=score.control,
                    candidate=score.candidate,
                    gain=gain,
                    improved=int((series.control > series.candidate).sum()),
                    round_gain=(rounds.control - rounds.candidate).mean(),
                    window_gain=(windows.control - windows.candidate).mean(),
                )
            )
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "clock.csv", index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
