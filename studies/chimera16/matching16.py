"""Compare two assignments with identical source and recipient sets."""

import numpy as np
import pandas as pd
from edge16 import outcomes
from history16 import OUT, development, load_forecasts

# isort: split
from firstweight15 import interval
from swing15 import weights


def main():
    dev, _, _ = load_forecasts()
    d, h, _, _ = development()
    _, truth = outcomes(d, h)
    y = truth[: len(dev)]
    a, b = np.triu_indices(10, 1)
    i, j = np.nonzero((a // 5 == b // 5) & ((y[:, a] == 1).sum(2) == 1) & ((y[:, b] == 1).sum(2) == 1))
    u, v = a[j], b[j]
    x, z = y[i, u].argmax(1), y[i, v].argmax(1)
    i, u, v, x, z = [t[x != z] for t in [i, u, v, x, z]]
    assert (y[i, u, z] == 0).all() and (y[i, v, x] == 0).all()
    ix, count = np.unique(i, return_counts=True)
    frame = dev.iloc[ix]
    w = weights(frame)
    rows = []
    for split in ["teams", "maps"]:
        for profile, key in [("edge", "person"), ("spatial", "peer"), ("spatial", "person")]:
            p = np.load(OUT / f"{profile}-{split}-events.npz")[key].mean(0, dtype=float)
            actual = p[i, u, x] * p[i, v, z]
            swapped = p[i, u, z] * p[i, v, x]
            rate = np.bincount(i, weights=(actual > swapped) + 0.5 * (actual == swapped))[ix] / count
            rows.append(
                dict(
                    split=split,
                    profile=profile,
                    mode=key,
                    windows=len(ix),
                    comparisons=len(i),
                    accuracy=w @ rate,
                    **interval(frame, w, rate - 0.5),
                )
            )
    report = pd.DataFrame(rows)
    print(report.to_string(index=False))
    report.to_csv(OUT / "matching.csv", index=False)


if __name__ == "__main__":
    main()
