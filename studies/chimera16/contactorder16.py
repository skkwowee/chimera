"""Incremental loss-sequence forecasts from responses to a teammate's exposure."""

import numpy as np
import pandas as pd
from contactgroup16 import comparisons
from history16 import OUT, load_forecasts
from order16 import interval, score, sequence, weights
from orderparts16 import main
from readyorder16 import builder as ready
from routescore16 import forecast


def builder(h, state, full):
    base = ready(h, state, full)["counts"]
    r, a, b, c, t, matched, live, distances, start, prior, idx, *_ = comparisons(h[:, -9:])
    ok = matched & live[r, t + 2, b]

    def reduce(values):
        out = np.zeros((len(h), 2))
        np.add.at(out, (r[ok], a[ok] // 5), values[ok])
        return out

    count = reduce(np.ones(len(r)))

    def avg(x):
        return reduce(x) / count.clip(min=1)

    common = np.column_stack(
        [
            base,
            count.clip(max=4) / 4,
            avg((8 - t) / 8),
            avg(start[idx, a] / 1500),
            avg(prior[idx, a] / 250),
            avg(prior[idx, c] / 250),
            avg(~live[r, -1, a]),
            avg(~live[r, -1, c]),
            avg(~live[r, -1, b]),
        ]
    )
    change = (start - distances(2) - prior) / 250

    def motion(j):
        x = change[idx, j]
        return np.column_stack([common, avg(x), avg(np.maximum(x, 0))])

    return dict(common=common, actual=motion(a), quiet=motion(c))


def evaluate(profile="contactorder", pairs=None):
    dev = load_forecasts()[0]
    n = len(dev)
    w = weights(dev)
    y = dev.win.to_numpy()
    rows = []
    for split in ("teams", "maps"):
        q = dict(np.load(OUT / f"{profile}-{split}-local.npz"))
        p, loss = forecast(split, q, np.arange(n), np.eye(8)[sequence()[:n]])
        for ref, key in pairs or [
            ("counts", "common"),
            ("counts", "actual"),
            ("common", "actual"),
            ("quiet", "actual"),
        ]:
            for task, l, r in [
                ("sequence", loss[ref], loss[key]),
                ("winner", (p[ref] - y) ** 2, (p[key] - y) ** 2),
            ]:
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        control=ref,
                        model=key,
                        reference=w @ l,
                        brier=w @ r,
                        ece=score(p[key], y, w)["ece"] if task == "winner" else None,
                        **interval(dev, w, l - r),
                    )
                )
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / f"{profile}.csv", index=False)
    print(frame.to_string(index=False))


if __name__ == "__main__":
    main(builder, "contactorder")
    evaluate()
