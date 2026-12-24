"""Evaluate team probability separately from slot choice including the null branch."""

import numpy as np
import pandas as pd
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasesergefit16 import data, folds, read, spool, store, voile
from crocoiteeuclasevoilefuture16 import OUT


def main():
    b, d, *_ = data()
    o = read("data", spool)
    ix = read("grid", voile)["ix"]
    z = read("race", store)
    h = z["h"]
    r = o["r"][ix]

    def add(a):
        out = np.zeros((len(r), 3))
        np.add.at(out, h, a)
        return out

    def err(p):
        diff = p - z["y"]
        team = add(diff) ** 2
        return np.c_[team, team + add(diff**2)]

    rows = []
    for k, _, _ in folds(b, o["src"]):
        vals = {name[len(k) :]: err(q) for name, q in z.items() if name.startswith(k)}
        tests = [
            ("moving", "base"),
            ("moving", "other"),
            ("exposed", "moving"),
            ("current", "moving"),
            ("current", "old"),
            ("current", "swap"),
            ("currenthold", "current"),
            ("currenthold", "exposed"),
            ("currenthold", "oldhold"),
            ("currenthold", "swaphold"),
            ("cue", "current"),
        ]
        for scope, mask in [("all", r >= 0), ("multi", o["live"][ix, 5:].sum(1) > 1)]:
            compare(
                rows,
                d,
                r,
                mask & o["core"][ix],
                0,
                scope,
                k[:-1],
                vals,
                tests,
                ["tap4", "before", "any", "slot4", "slotbefore", "slotany"],
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasesergewho.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
