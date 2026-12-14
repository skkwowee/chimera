"""Evaluate sensitivity to six-series subsets of the existing team-excluded development results."""

import hashlib
from itertools import combinations

import numpy as np
import pandas as pd
from features14 import HERE, OUT
from report14 import report
from search14 import TASKS
from unseen14 import partition


def load_forecasts():
    d = pd.read_csv(OUT / "rows.csv")
    idx = np.flatnonzero(d.fold >= 0)
    np.testing.assert_array_equal(idx, np.arange(len(idx)))
    y = np.load(OUT / "labels.npy")[idx]
    signature = hashlib.sha256((HERE / "development/pool18.json").read_bytes()).hexdigest()
    predictions = {
        model: {task: np.full((len(idx), 5 if task == "endpoint" else 2), np.nan) for task in TASKS}
        for model in ["control", "candidate"]
    }
    for fold in range(8):
        tr, te = partition(d, fold)
        with np.load(OUT / f"unseen18/fold{fold}.npz") as z:
            assert z["key"].item() == signature
            np.testing.assert_array_equal(tr, z["tr"])
            np.testing.assert_array_equal(te, z["te"])
            for model, forecasts in predictions.items():
                for task, p in forecasts.items():
                    p[te] = z[f"{model}_{task}"]
    return d.iloc[idx], y, predictions


def main():
    d, y, predictions = load_forecasts()
    idx = np.arange(len(d))
    full = report(d, y, **predictions)
    gains = full["series"].pivot(index="series", columns="task", values="gain")[TASKS]
    np.testing.assert_allclose(
        gains.mean(), pd.read_csv(HERE / "development/unseen18.csv").set_index("task").loc[TASKS, "gain"]
    )
    six = np.array(list(combinations(range(len(gains)), 6)))
    assert six.shape == (8008, 6)
    draws = gains.to_numpy()[six]
    results = []
    for j, task in enumerate(TASKS):
        mean = draws[:, :, j].mean(1)
        lo, mid, hi = np.quantile(mean, [0.025, 0.5, 0.975])
        results.append(
            dict(
                task=task,
                subsets=len(mean),
                positive=int((mean > 0).sum()),
                majority=int(((draws[:, :, j] > 0).sum(1) > 3).sum()),
                minimum=mean.min(),
                p025=lo,
                median=mid,
                p975=hi,
                maximum=mean.max(),
            )
        )
    # Exercise the paired report with a six-series development sample, including all task decisions.
    subset = d.iloc[idx].series.isin(gains.index[six[0]]).to_numpy()
    trial = report(
        d.iloc[idx[subset]].reset_index(drop=True),
        y[subset],
        **{k: {t: p[subset] for t, p in v.items()} for k, v in predictions.items()},
    )
    np.testing.assert_allclose(trial["summary"].set_index("task").loc[TASKS, "gain"], draws[0].mean(0))
    assert (trial["summary"].series == 6).all()
    table = pd.DataFrame(results)
    table.to_csv(OUT / "six.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
