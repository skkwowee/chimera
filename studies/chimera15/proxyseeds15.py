"""Measure sensitivity to all twenty matched three-seed subsets of six fits."""

from itertools import combinations

import numpy as np
import pandas as pd
from integrate15 import offset
from proxy15 import MODES
from swing15 import DEST, load_forecasts, weights
from transitions15 import targets


def main():
    from features14 import development

    d, y, m = load_forecasts()
    f, h, r, labels = development()
    np.testing.assert_array_equal(labels[: len(d)], y)
    active = (h[: len(y), -1, :, 5] > 0).all(1)
    states = targets(f, h, r)[0][: len(d), :, 1]
    changed = np.isin(y, [0, 2])
    ten = changed & active & (states > 0).any(1)
    assert ten.sum() == 658
    models = {k: np.load(DEST / f"proxy-{k}.npy") for k in MODES}
    assert all(q.shape == (6, len(d)) for q in models.values())
    rows = []
    for group, mask in [("all", changed), ("ten", ten)]:
        w = weights(d[mask])
        fixed = m["candidate"]["direction"][mask, 1].astype(float)
        truth = y[mask] == 2
        for size in [1, 3]:
            losses = []
            for ix in combinations(range(6), size):
                scores = {}
                for k, q in models.items():
                    p = offset(0.75 * fixed + 0.25 * q[list(ix)][:, mask].mean(0), 0.15)
                    scores[k] = w @ (p - truth) ** 2
                losses.append(scores)
            table = pd.DataFrame(losses)
            for ref in ["off", "shuffle", "neutral"]:
                for k in MODES[3:]:
                    gain = table[ref] - table[k]
                    rows.append(
                        dict(
                            group=group,
                            seeds=size,
                            control=ref,
                            recipe=k,
                            subsets=len(gain),
                            improved=(gain > 0).sum(),
                            minimum=gain.min(),
                            median=gain.median(),
                            maximum=gain.max(),
                        )
                    )
    out = pd.DataFrame(rows)
    print(out.query("seeds==3 and control=='off'").round(6).to_string(index=False))
    out.to_csv(DEST / "proxy_subsets.csv", index=False)


if __name__ == "__main__":
    main()
