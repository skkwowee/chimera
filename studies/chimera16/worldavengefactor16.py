"""Decompose current-state round Brier across all feature subsets and three ridge penalties. Development only."""

from functools import partial
from math import comb

import numpy as np
import pandas as pd
from scipy.special import expit
from worldavengeadvance16 import OUT, compare, run, study


def factor(rows, split, meta, g, use, k, sw, truth, down, ctx, side, pool, full, risk, value, y, values, f):
    n0, n1, h0, h1, hp = ctx[:, -5:].T
    own = np.where(side > 0, n0, n1)
    opp = np.where(side > 0, n1, n0)
    extra = (
        side[:, None] * np.c_[hp - 0.5, (own - opp) / 3, (own + opp - 5) / 4, own == 1, opp == 1, (h0 - h1) * side / 3]
    )
    np.testing.assert_allclose(extra[:, [1, 5]], np.c_[n0 - n1, h0 - h1] / 3)
    blocks = {"health": [0], "size": [2], "last": [3, 4], "redundant": [1, 5]}

    def score(cols, pen):
        mat = np.c_[ctx, extra[:, sorted(cols)]]
        pred = expit((mat * value(mat, pen=pen)).sum(1))
        return ((pred - y) ** 2)[:, None]

    def cols(mask):
        return [c for j, v in enumerate(blocks.values()) if mask & (1 << j) for c in v]

    for pen in (10, 30, 90):
        models = {m: score(cols(m), pen) for m in range(16)}
        if pen == 30:
            np.testing.assert_allclose(models[0], values["direct"], atol=1e-9)
        results = {"all": models[15], "base": models[0], "countsOnly": score([1], pen), "hpOnly": score([5], pen)}
        tests = [("all", "base"), ("countsOnly", "base"), ("hpOnly", "base")]
        changes = []
        for j, label in enumerate(blocks):
            bit = 1 << j
            results[label] = models[bit]
            results["no_" + label] = models[15 - bit]

            # Average paired losses over all orders of adding the blocks.
            def average(include, models=models, bit=bit):
                return sum(models[m | include] / (4 * comb(3, m.bit_count())) for m in range(16) if not m & bit)

            a, b = average(bit), average(0)
            changes.append(a - b)
            results["with_" + label] = a
            results["without_" + label] = b
            tests.extend([(label, "base"), ("all", "no_" + label), ("with_" + label, "without_" + label)])
        np.testing.assert_allclose(sum(changes), models[15] - models[0], atol=1e-12)
        compare(rows, meta, g, use, 16, f"pen{pen}", split, results, tests, ["winner"])
        print(split, pen, flush=True)


if __name__ == "__main__":
    rows = []
    run(partial(study, cache={}, rows=rows, calls=[], extension=factor), motion=True)
    pd.DataFrame(rows).to_csv(OUT / "worldavengefactor16_scores.csv", index=False, float_format="%.10f")
