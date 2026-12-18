"""Measure team, source and victim utility predictions and expected round changes."""

import sys

import numpy as np
import pandas as pd
from burnrace16 import I, J, targets
from history16 import OUT, development, folds, load_forecasts
from order16 import context, interval, score, weights
from sklearn.linear_model import LogisticRegression


def by(z, ids):
    return np.column_stack([z[:, :50][:, ids == i].sum(1) for i in np.unique(ids)] + [z[:, -1]])


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    w = weights(dev)
    state = context(d, h)[1]
    rows = []
    flight = "--flight" in sys.argv
    for kind in (1,) if flight else (1, 2):
        y = targets(kind).astype(float)
        truth = by(y, I // 5)
        for split in ("maps", "teams"):
            ref = np.load(OUT / f"forkmix-{split}-local.npz")["both"]
            profile = "flightrace" if flight else f"burnrace{kind}"
            data = dict(np.load(OUT / f"{profile}-{split}-local.npz"))
            value = np.full((n, 3), np.nan)
            for _, _, tr, te in folds(d, split == "maps"):
                if not len(te):
                    continue
                reg = LogisticRegression(C=0.25, max_iter=400).fit(np.c_[state[tr], truth[tr]], d.win.to_numpy()[tr])
                for k in range(3):
                    value[te, k] = reg.predict_proba(np.c_[state[te], np.tile(np.eye(3)[k], (len(te), 1))])[:, 1]
            comparisons = [("time", "base"), ("time", "sender")]
            if kind == 2:
                comparisons.extend([("origin", "time"), ("origin", "receiver"), ("origin", "base")])
            if flight:
                comparisons = [
                    ("age", "time"),
                    ("now", "age"),
                    ("bounce", "now"),
                    ("bounce", "free"),
                    ("bounce", "peer"),
                    ("full", "bounce"),
                    ("full", "time"),
                ]
            for model, key in comparisons:
                u, v = data[key], data[model]
                adj = (ref + 0.5 * ((by(v, I // 5) - by(u, I // 5)) * value).sum(1)).clip(0, 1)
                tasks = [
                    ("pair", y[:n], u, v),
                    ("win", dev.win.to_numpy(), ref, adj),
                    ("any", 1 - y[:n, -1], 1 - u[:, -1], 1 - v[:, -1]),
                ]
                for name, ids in (("source", I), ("victim", J), ("side", I // 5)):
                    tasks.append((name, by(y[:n], ids), by(u, ids), by(v, ids)))
                for task, t, p, q in tasks:
                    a = (p - t) ** 2
                    b = (q - t) ** 2
                    if t.ndim == 2:
                        a, b = a.sum(1), b.sum(1)
                    rows.append(
                        dict(
                            kind=kind,
                            split=split,
                            task=task,
                            model=model,
                            control=key,
                            events=(y[:n, -1] == 0).sum(),
                            baseline=w @ a,
                            brier=w @ b,
                            ece=score(q, t, w)["ece"] if t.ndim == 1 else np.nan,
                            **interval(dev, w, a - b),
                        )
                    )
    pd.DataFrame(rows).to_csv(OUT / ("flightscore.csv" if flight else "burnscore.csv"), index=False)


if __name__ == "__main__":
    main()
