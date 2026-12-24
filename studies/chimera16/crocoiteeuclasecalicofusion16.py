"""Exchange event mass, unordered pairing and direction between the two models."""

import numpy as np
import pandas as pd
from crocoiteeuclasecalicoblend16 import OUT, compare, data, folds, grid, mixture, pop, read, store, weave
from crocoiteeuclasecalicofight16 import pairs


def main():
    b, d, src, n, *_ = data()
    bank = grid()
    a = read("data", weave)
    f = read("field", pop)
    direct = read("direct", store)
    e, rev, yes, y = pairs(a)
    i = a["i"][e]
    rows = []
    for k, _, _ in folds(b, src):
        q = dict(mixture(k, f, bank))["avg"]
        p = direct[k + "motion"]
        qm = q[e] + q[rev]
        pm = p[e] + p[rev]
        qt = np.bincount(i, qm)
        pt = np.bincount(i, pm)
        qs = q[e] / qm
        ps = p[e] / pm
        options = {
            "direct": (pm, ps),
            "avg": (qm, qs),
            "mix": ((pm + qm) / 2, (p[e] + q[e]) / (pm + qm)),
            "time": (qm * pt[i] / qt[i], qs),
            "who": (pm * qt[i] / pt[i], qs),
            "side": (qm, ps),
            "reverse": (pm, qs),
        }
        vals = {}
        for tag, (mass, ratio) in options.items():
            event = np.bincount(i, mass - yes) ** 2
            left = mass * ratio - y
            right = mass * (1 - ratio) - (yes & ~y)
            vals[tag] = np.c_[
                event,
                event + np.bincount(i, (mass - yes) ** 2),
                event + np.bincount(i, left**2 + right**2),
                event + np.bincount(i, left) ** 2 + np.bincount(i, right) ** 2,
            ][: len(src)]
        tests = [
            ("direct", "avg"),
            ("mix", "direct"),
            ("mix", "avg"),
            ("time", "avg"),
            ("who", "avg"),
            ("side", "avg"),
            ("reverse", "direct"),
        ]
        compare(rows, d, n["r"], n["r"] >= 0, 0, "all", k[:-1], vals, tests, ["event", "meeting", "pair", "side"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasecalicofusion.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
