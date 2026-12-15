"""Measure complementarity of timing and displacement across equal-size seed allocations."""

from itertools import combinations

import numpy as np
import pandas as pd
from candidate15 import construct
from checkroles15 import contrasts
from integrate15 import summary
from robust15 import omit, outcomes
from sixscene15 import change, update
from swing15 import DEST, load_forecasts, weights


def main():
    d, y, m = load_forecasts()
    ref = m["candidate"]
    base = construct(ref)["both"]
    models = {
        "control": np.load(DEST / "refitfine-partial.npy"),
        "time": np.concatenate([np.load(DEST / f"{k}-both.npy") for k in ("timing", "repeattiming")]),
        "center": np.load(DEST / "centeredbase-partial.npy"),
        "combined": np.load(DEST / "centeredtime-both.npy"),
    }
    a = {k: v[:, :, [0, 2]].sum(2) for k, v in models.items()}
    assert all(v.shape == (6, len(d)) for v in a.values())
    valid = y < 3
    w = weights(d[valid])
    target = (y[valid] != 1).astype(float)
    endpoints = {k: update(base, v) for k, v in a.items()}

    def loss(p):
        return w @ np.square(change(p)[valid] - target)

    rows = []
    parts = []
    for left, right in combinations(a, 2):
        key = left + "_" + right
        blend = update(base, np.concatenate([a[left], a[right]]))
        endpoints[key] = blend
        mean = (loss(endpoints[left]) + loss(endpoints[right])) / 2
        disagreement = w @ np.square((change(endpoints[left]) - change(endpoints[right]))[valid]) / 4
        np.testing.assert_allclose(mean - disagreement, loss(blend), rtol=0, atol=1e-12)
        parts.append(dict(recipe=key, mean_loss=mean, disagreement=disagreement, brier=loss(blend)))
        for indices in combinations(range(6), 3):
            v = np.where(np.isin(np.arange(6), indices)[:, None], a[left], a[right])
            out = update(base, v)
            rows.append(
                dict(
                    recipe=key,
                    left_seeds="".join(map(str, indices)),
                    brier=loss(out),
                    gain=loss(endpoints["control"]) - loss(out),
                )
            )
    endpoints["all"] = update(base, np.concatenate(list(a.values())))
    paired = contrasts(d[valid], target, {k: change(v)[valid] for k, v in endpoints.items()})
    table = pd.concat(
        [
            summary(d, y, {**ref, "endpoint": endpoints["control"]}, p).assign(recipe=k)
            for k, p in endpoints.items()
            if k != "control"
        ],
        ignore_index=True,
    )
    errors = {k: outcomes(p, y) for k, p in endpoints.items()}
    sensitivity = pd.concat(
        [
            omit(d, y, errors, k, ("control",)).query("task!='direction'").assign(recipe=k)
            for k in ("center", "time", "time_center", "all")
        ],
        ignore_index=True,
    )
    equal = pd.DataFrame(rows)
    assert len(equal) == 120
    for name, df in [
        ("paired", paired),
        ("endpoint", table),
        ("equal", equal),
        ("components", pd.DataFrame(parts)),
        ("omit", sensitivity),
    ]:
        df.to_csv(DEST / f"relativeblend_{name}.csv", index=False)
    print(paired[["recipe", "brier", "gain", "lower", "upper", "improved"]].round(7).to_string(index=False))
    print(equal.groupby("recipe").gain.agg(["min", "mean", "max"]).round(7))
    print(table[["recipe", "candidate", "gain", "lower", "upper", "improved"]].round(7).to_string(index=False))


if __name__ == "__main__":
    main()
