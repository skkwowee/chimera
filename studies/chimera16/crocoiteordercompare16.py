"""Order decompositions and a retrospective round-balanced timing audit."""

import numpy as np
import pandas as pd
from crocoiteorderfactor16 import FILE, combine
from crocoiteorderscore16 import FILE as FLAT
from crocoiteorderscore16 import (
    NAMES,
    OLD,
    development,
    endpoints,
    g,
    labels,
    lift,
    local,
    m,
    order,
    plans,
    read,
)


def main():
    z, _, bank = read(FILE)
    b = local(z, bank)
    d = development()[0]
    units = plans(b, bank)
    bins, _, a, h = labels(z, bank)
    gold = np.eye(10)[order(a, h)]
    rows = []
    with np.load(OLD) as old, np.load(FLAT) as flat:
        for source in (old, flat):
            for key in ("r", "t", "u", "ix", "player", "helper", "rival"):
                np.testing.assert_array_equal(bank[key], source[key])
        for split, cv in g.clocks(d, dict(r=np.array([], int)), b["r"]):
            prev = old[split + "_full"]
            base = lift(cv, prev, bins, gold)
            pred = dict(old=base, flat=flat[split + "_full"], direct=flat[split + "_direct"])
            for name in ("row", "sqrt", "round", "noshot"):
                pred[name] = bank[split + "_" + name]
                pred[name + "inner"] = combine(prev, bank[split + "_" + name + "inner"])
            pred["mix"] = (pred["sqrt"] + pred["rowinner"]) / 2

            def loss(p):
                return np.c_[((p - gold) ** 2).sum(1), (endpoints(p) - endpoints(gold)) ** 2]

            err = {name: loss(p) for name, p in pred.items()}
            prior = {
                name: ((old[split + "_" + name] - np.eye(9)[bins]) ** 2).sum(1)[:, None]
                for name in ("direct", "full", "survival")
            }
            for scope, (r, reduce) in units.items():
                meta = d.iloc[r].reset_index(drop=True)
                for name, v in err.items():
                    if name != "old":
                        g.summarize(
                            rows,
                            meta,
                            "order",
                            split,
                            scope,
                            "old_vs_" + name,
                            ["joint"] + NAMES,
                            reduce(err["old"]),
                            reduce(v),
                        )
                for name in ("direct", "survival"):
                    g.summarize(
                        rows,
                        meta,
                        "bins",
                        split,
                        scope,
                        name + "_vs_full",
                        ["joint"],
                        reduce(prior[name]),
                        reduce(prior["full"]),
                    )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiteordercompare.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
