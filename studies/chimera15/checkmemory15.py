"""Paired matched history comparisons and endpoint contribution by map."""

import numpy as np
import pandas as pd
from candidate15 import construct
from compare15 import data, evaluate
from context15 import compare
from history15 import blend
from memory15 import lag_index
from swing15 import DEST, load_forecasts, weights


def main():
    compare("memory", 6)
    frame, y, base, valid = data()
    dev, labels, models = load_forecasts()
    estimates = {
        k: blend("memory-17-1-1-" + k, valid, base) for k in ["zero", "current", "five", "fifteen", "average", "start"]
    }
    rows = []
    for key in ["zero", "current"]:
        for mode in ["five", "fifteen", "average", "start"]:
            for subset in ["all", "available"]:
                if subset == "available" and mode not in ["five", "fifteen"]:
                    continue
                idx = (
                    np.ones(len(y), bool)
                    if subset == "all"
                    else (lag_index(dev, 5 if mode == "five" else 15) >= 0)[valid]
                )
                rows.append(
                    evaluate(frame[idx], y[idx], estimates[key][idx], {mode: estimates[mode][idx]}).assign(
                        control=key, subset=subset, windows=int(idx.sum())
                    )
                )
    paired = pd.concat(rows, ignore_index=True)
    paired.to_csv(DEST / "memory_paired.csv", index=False)
    print(
        paired[["control", "recipe", "subset", "windows", "gain", "lower", "upper", "improved"]]
        .round(6)
        .to_string(index=False)
    )
    ref = models["candidate"]
    predictions = construct(ref)

    def loss(p):
        return np.square(p - np.eye(5)[labels]).sum(1)

    gain = loss(predictions["offsets"]) - loss(predictions["both"])
    w = weights(dev)
    parts = []
    for name in sorted(dev["map"].unique()):
        idx = dev["map"].eq(name).to_numpy()
        parts.append(
            dict(
                map=name,
                windows=int(idx.sum()),
                series=dev[idx].series.nunique(),
                mass=w[idx].sum(),
                conditional_gain=w[idx] @ gain[idx] / w[idx].sum(),
                contribution=w[idx] @ gain[idx],
                equal_series_gain=weights(dev[idx]) @ gain[idx],
            )
        )
    maps = pd.DataFrame(parts)
    np.testing.assert_allclose(maps.contribution.sum(), w @ gain)
    maps.to_csv(DEST / "map_contribution.csv", index=False)
    print(maps.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
