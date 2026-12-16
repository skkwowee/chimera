"""Separate predicting that a neighbour changes from forecasting the replacement identity."""

import numpy as np
import pandas as pd
from checksubstitute15 import interval
from partner15 import targets
from revision15 import windows
from swing15 import DEST, load_forecasts, weights


def main():
    from features14 import development

    dev, _, _ = load_forecasts()
    d, h, _, _ = development()
    prev, groups = windows(d, h)
    n = len(dev)
    eligible, now, later = targets(h[:n], prev[:n])
    stable = np.zeros(n, bool)
    j = np.flatnonzero(prev[:n] >= 0)
    stable[prev[j]] = groups["stable"][j]
    rows = []
    for suffix in ("", "maps"):
        pred = {key: np.load(DEST / f"partner{suffix}-local-{key}.npy") for key in ("distance", "motion", "context")}
        for side, label in enumerate(("team", "opponents")):
            last = now[:, side]
            truth = later[:, side]
            changed = last != truth
            valid = (truth >= 0) & stable[:, None]
            alternative = valid & changed & (eligible[:, side].sum(-1) >= 3)
            for task, mask in (("switch", valid), ("replacement", alternative)):
                i, a = np.nonzero(mask)
                count = np.bincount(i, minlength=n)
                ix = count > 0
                frame = dev[ix]
                wt = weights(frame)
                loss = {}
                hit = {}
                for key, p in pred.items():
                    q = p[i, side, a].astype(float)
                    row = np.arange(len(i))
                    old = last[i, a]
                    if task == "switch":
                        prob = 1 - q[row, old]
                        y = changed[i, a]
                        error = (prob - y) ** 2
                        correct = (prob > 0.5) == y
                    else:
                        q[row, old] = 0
                        assert np.all(q.sum(1) > 0)
                        q /= q.sum(1, keepdims=True)
                        y = truth[i, a]
                        error = ((q - np.eye(10)[y]) ** 2).sum(1)
                        correct = q.argmax(1) == y
                    loss[key] = np.bincount(i, weights=error, minlength=n)[ix] / count[ix]
                    hit[key] = wt @ (np.bincount(i, weights=correct, minlength=n)[ix] / count[ix])
                for ctrl, key in (("distance", "motion"), ("motion", "context"), ("distance", "context")):
                    rows.append(
                        dict(
                            split=suffix or "teams",
                            side=label,
                            task=task,
                            control=ctrl,
                            recipe=key,
                            windows=len(frame),
                            players=len(i),
                            baseline_hit=hit[ctrl],
                            hit=hit[key],
                            reference=wt @ loss[ctrl],
                            brier=wt @ loss[key],
                            **interval(frame, wt, loss[ctrl] - loss[key]),
                        )
                    )
    table = pd.DataFrame(rows)
    table.to_csv(DEST / "partnerswitch.csv", index=False)
    print(table.query('control=="distance" and recipe=="context"').round(6).to_string(index=False))


if __name__ == "__main__":
    main()
