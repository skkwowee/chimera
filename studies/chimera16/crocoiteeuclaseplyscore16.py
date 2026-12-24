"""Probability quality for all candidate pairs with the null outcome included."""

import numpy as np
import pandas as pd
from crocoiteeuclasehankdistill16 import OUT, data
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclaseweftinfluence16 import forecasts


def main():
    b, d, src, n, *_ = data()
    r = n["r"]
    from crocoiteeuclaseplyoptions16 import inputs

    p, m, f, options = inputs()
    i = p["i"]
    first = np.r_[0, np.flatnonzero(np.diff(i)) + 1]
    choice = np.bincount(i) > 1
    rows = []

    for k, _, _ in forecasts(b, src):
        values = {}
        for tag, prob in options(k):
            mass = np.add.reduceat(prob, first)
            assert (mass <= 1.000001).all()
            binary = (mass - m["y"]) ** 2
            err = (prob - p["y"]) ** 2

            def personal(j, prob=prob, binary=binary):
                agg = np.bincount(i * 10 + j, weights=prob - p["y"], minlength=len(r) * 10)
                return (agg.reshape(-1, 10) ** 2).sum(1) + binary

            values[tag] = np.c_[np.add.reduceat(err, first) + binary, binary, personal(p["u"]), personal(p["v"])]
        tests = [("focus", tag) for tag in ["lead", "now", "feet", "joint", "nav", "wrong", "closing"]] + [
            ("pairroute", "focus"),
            ("pairnow", "pairroute"),
            ("pairnow", "pairwrong"),
            ("pairnow", "pairold"),
            ("pairnow", "pairflags"),
            ("pairboth", "pairroute"),
            ("pairclosing", "pairroute"),
            ("paircue", "pairfake"),
            ("blend", "mix"),
            ("blend", "lead"),
        ]
        for scope, mask in [("all", r >= 0), ("choice", choice), ("alone", ~choice)]:
            compare(rows, d, r, mask, 0, scope, k[:-1], values, tests, ["pair", "mass", "t", "ct"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseplyscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
