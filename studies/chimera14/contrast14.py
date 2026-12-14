"""Split five-class development Brier into orthogonal squared errors."""

import numpy as np
import pandas as pd
from features14 import HERE, OUT
from reliability14 import weights
from six14 import load_forecasts


def main():
    d, y, pred = load_forecasts()
    axes = {
        "continuation": [2, 2, 2, -3, -3],
        "change_vs_stable": [1, -2, 1, 0, 0],
        "change_direction": [-1, 0, 1, 0, 0],
        "ending_side": [0, 0, 0, -1, 1],
    }
    basis = np.array(list(axes.values()), float)
    basis /= np.linalg.norm(basis, axis=1, keepdims=True)
    np.testing.assert_allclose(basis.T @ basis, np.eye(5) - 0.2, atol=1e-14)
    scores = {}
    for name, forecast in pred.items():
        error = forecast["endpoint"].astype(float) - np.eye(5)[y]
        scores[name] = np.square(error @ basis.T)
        np.testing.assert_allclose(scores[name].sum(1), np.square(error).sum(1), atol=1e-12)
    ref = pd.read_csv(HERE / "development/clock.csv").query("task=='endpoint'").set_index("period")
    groups = {
        "all": d,
        "before30": d[d.seconds < 30],
        "30to59": d[d.seconds.between(30, 59)],
        "60to89": d[d.seconds.between(60, 89)],
        "90plus": d[d.seconds >= 90],
    }
    rows = []
    for period, frame in groups.items():
        w = weights(frame)
        means = {name: w @ score[frame.index] for name, score in scores.items()}
        for name, score in means.items():
            np.testing.assert_allclose(score.sum(), ref.loc[period, name])
        diff = means["control"] - means["candidate"]
        series = (
            pd.DataFrame((scores["control"] - scores["candidate"])[frame.index] * w[:, None])
            .groupby(frame.series.to_numpy())
            .sum()
        )
        np.testing.assert_allclose(series.sum(), diff)
        for j, axis in enumerate(axes):
            rows.append(
                dict(
                    period=period,
                    contrast=axis,
                    control=means["control"][j],
                    candidate=means["candidate"][j],
                    gain=diff[j],
                    share=diff[j] / diff.sum(),
                    improved=int((series[j] > 0).sum()),
                )
            )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "contrast.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
