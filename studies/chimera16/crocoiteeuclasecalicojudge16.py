"""Do better predictions of which player wins a duel transfer to the round?"""

import numpy as np
import pandas as pd
from crocoiteeuclasecalicoblend16 import OUT, compare, data, folds, grid, mixture, pop, read, store, weave
from crocoiteeuclasecalicofight16 import pairs


def main():
    b, d, src, n, *_ = data()
    bank = grid()
    a = read("data", weave)
    f = read("field", pop)
    fight = read("fight", store)
    turn = read("turn", store)
    ref = read("value", store)
    e, rev, yes, y = pairs(a)
    i = a["i"][e]
    rows = []
    for k, _, _ in folds(b, src):
        q = dict(mixture(k, f, bank))["avg"]
        mass = q[e] + q[rev]
        direction = q[e] / mass
        vals = {}
        for tag in ["original", "base", "now", "motion", "lag", "wrong", "cue", "half"]:
            p = (
                direction
                if tag == "original"
                else fight[k + tag]
                if tag != "half"
                else 0.5 * (direction + fight[k + "motion"])
            )
            cond = np.bincount(i, yes * (p - y) ** 2)
            joint = (
                np.bincount(i, (mass * p - y) ** 2 + (mass * (1 - p) - (yes & ~y)) ** 2)
                + (np.bincount(i, mass - yes)) ** 2
            )
            for mode in ["plain", "return"]:
                if tag == "original":
                    np.testing.assert_allclose(turn[k + mode + tag], ref[k + mode + "avg"], atol=1e-8)
            vals[tag] = np.c_[
                cond[: len(src)],
                joint[: len(src)],
                (turn[k + "plain" + tag] - turn["y"]) ** 2,
                (turn[k + "return" + tag] - turn["y"]) ** 2,
            ]
        tests = [("motion", t) for t in ["original", "now", "base", "lag", "wrong"]] + [
            ("cue", "motion"),
            ("half", "original"),
            ("half", "motion"),
        ]
        compare(
            rows,
            d,
            n["r"],
            n["r"] >= 0,
            0,
            "all",
            k[:-1],
            {tag: w[:, 1:] for tag, w in vals.items()},
            tests,
            ["pair", "plain", "return"],
        )
        key = n["r"].astype(np.int64) * 10**7 + n["tick"] + a["dt"][: len(src)]
        idx = np.flatnonzero(a["yes"][: len(src)])
        order = idx[np.argsort(n["tick"][idx])]
        first = order[np.unique(key[order], return_index=True)[1]]
        for tag, pick in [("given", idx), ("first", first)]:
            compare(
                rows,
                d,
                n["r"],
                np.isin(np.arange(len(src)), pick),
                0,
                tag,
                k[:-1],
                {t: w[:, :1] for t, w in vals.items()},
                tests,
                ["direction"],
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasecalicojudge.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
