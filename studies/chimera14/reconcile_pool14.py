"""Check whether consistent swing probabilities improve development forecasts."""

import json

import numpy as np
import pandas as pd
from blend14 import read
from calibrate14 import combine
from features14 import HERE, OUT
from search14 import scoring, target


def main():
    d = pd.read_csv(OUT / "rows.csv")
    y = np.load(OUT / "labels.npy")
    idx = np.flatnonzero(d.fold >= 0)
    np.testing.assert_array_equal(idx, np.arange(len(idx)))
    specs = json.loads((HERE / "development/pool12.json").read_text())
    p = {}
    truth = {}
    for task in ["endpoint", "direction"]:
        spec = specs[task]
        pred = {k: read(d, idx, k, task) for k in spec["neural"] + spec["trees"]}
        p[task] = combine(pred, **{k: spec[k] for k in ("neural", "trees", "share", "power")})
        truth[task] = target(d, y, task)
    joint = p["endpoint"]
    mass = joint[:, [0, 2]].sum(1, keepdims=True)
    implied = joint[:, [0, 2]] / mass
    take = truth["direction"][idx] >= 0
    print(
        "eligible",
        int(take.sum()),
        "disagreement",
        np.mean(implied[take].argmax(1) != p["direction"][take].argmax(1)),
        "gap",
        np.abs(implied[take, 1] - p["direction"][take, 1]).mean(),
    )
    rows = []
    for task in p:
        baseline = scoring(d, truth[task], idx, p[task])
        np.testing.assert_allclose(baseline.mean(), specs[task]["brier"])
        for share in [0, 0.25, 0.5, 0.75, 1]:
            q = implied * (1 - share) + p["direction"] * share
            z = joint.copy()
            z[:, [0, 2]] = mass * q
            np.testing.assert_allclose(z.sum(1), 1)
            if share == 0:
                np.testing.assert_allclose(z, joint)
            scores = scoring(d, truth[task], idx, z if task == "endpoint" else q)
            delta = baseline - scores
            rows.append(
                dict(
                    task=task,
                    share=share,
                    brier=scores.mean(),
                    gain=delta.mean(),
                    improved=int((delta > 1e-12).sum()),
                    series=len(scores),
                )
            )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "reconcile12.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
