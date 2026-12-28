"""Which exposure features predict CS2 round outcome at +16 ticks? Development only."""

from functools import partial

import numpy as np
import pandas as pd
import torch
from gapfresh16 import rotate
from scipy.special import expit
from worldavengerace16 import OUT, compare, experiment, run


def exposure(
    rows,
    split,
    meta,
    g,
    use,
    u,
    s,
    v,
    sign,
    now,
    target,
    fresh,
    mat,
    total,
    state,
    pen,
    value,
    loss,
    winners,
    *,
    extension=None,
):
    live = now[:, :, 5] > 0
    swap = rotate(live)[u, v]
    assert (live[u, swap] & (v // 5 == swap // 5)).all()
    group = 10 * u + s

    def summed(a):
        return np.bincount(group, a)[group]

    count = summed(np.ones(len(u)))
    assert ((swap != v) == (count > 1)).all()
    inv = now[:, :, 5:8] / np.array([100.0, 100.0, 4500.0])
    real = inv[u, v]
    wrong = inv[u, swap]
    mean = np.column_stack([summed(a) / count for a in real.T])
    for a, b in zip(real.T, wrong.T, strict=True):
        np.testing.assert_allclose(summed(a), summed(b), atol=1e-10)
    mult = np.bincount(10 * u + v)[10 * u + v]
    stock = np.column_stack([total(sign * a / mult) for a in real[:, 1:].T])
    base = np.c_[state, stock]

    def features(threat, inventory):
        flags = sign[:, None] * np.c_[np.ones(len(u)), count == 1, 1 / count, mean, inventory - mean]
        return np.column_stack([total(threat * a) for a in flags.T])

    x = features(mat[:, 10], real)
    rot = features(mat[:, 10], wrong)
    np.testing.assert_allclose(x[:, :6], rot[:, :6])

    def model(a, strength):
        design = np.c_[base, a]
        penalty = torch.cat([pen, pen.new_full((2,), 30), pen.new_full((a.shape[1],), strength)])
        coef = value(design, pen=penalty)
        return lambda b: loss(expit((np.c_[base, b] * coef).sum(1)))

    stock_only = model(x[:, :0], 30)(x[:, :0])
    if extension is not None:
        return extension(rows, split, meta, g, use, mat, real, wrong, features, model, stock_only)
    for strength in [10, 30, 90]:
        full = model(x, strength)
        scores = dict(original=winners["direct"], stock=stock_only, full=full(x), swap=full(rot))
        for name, a in [
            ("refit", rot),
            ("threat", x[:, :1]),
            ("numbers", x[:, :3]),
            ("team", x[:, :6]),
            ("hp", x[:, [0, 1, 2, 3, 6]]),
            ("equipment", x[:, [0, 1, 2, 4, 5, 7, 8]]),
            ("noHP", x[:, [0, 1, 2, 3, 4, 5, 7, 8]]),
            ("noGear", x[:, :7]),
            ("aim", features(mat[:, 7], real)),
            ("access", features(mat[:, 9], real)),
            ("near", features(mat[:, 6], real)),
            ("hit", features(mat[:, 13:15].sum(1), real)),
        ]:
            scores[name] = model(a, strength)(a)
        tests = [("full", key) for key in scores if key != "full"] + [
            (key, "stock") for key in ["threat", "numbers", "team", "hp", "equipment", "aim", "access", "near", "hit"]
        ]
        compare(rows, meta, g, use, 16, f"exposure{strength}", split, scores, tests, ["winner"])
    print(split, "exposure done", flush=True)


if __name__ == "__main__":
    rows = []
    run(partial(experiment, cache={}, rows=rows, audit=[], extension=exposure), motion=True)
    pd.DataFrame(rows).to_csv(OUT / "worldavengeexposure16_scores.csv", index=False, float_format="%.10f")
