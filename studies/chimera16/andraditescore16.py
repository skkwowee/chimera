"""Andradite. Immediate fatalities and two-second exchange outcomes.

Uniform impact weights, average over living slots for individual risks.
Strict excludes the current map, tournament and both clubs. Clean also
excludes overlapping demo players. Refit across teams or maps separately.
Series intervals hold the development forecasts fixed. Only the added
empirical correction changes in flat, one, othergun, older and fixed.
"""

import numpy as np
import pandas as pd
from andraditenet16 import OUT, TEST, old, path
from hiddenitenet16 import path as wound
from prehniteburst16 import times
from prehnitescore16 import SPLIT, boot, data, price, read, record, risks, scopes


def errors(z, s, k, where, table):
    p = read(z, s, k, where)
    return {**times(z, p), **risks(z, p, table)}


def main():
    z = data()
    masks = scopes(z)
    live = z["t"]["live"]
    few = ((z["hp"] <= 0.30) & live).any(1)
    masks.update(fragile=np.flatnonzero(few), healthy=np.flatnonzero(~few))
    stats = {k: boot(z, i) for k, i in masks.items()}
    rows = []
    for s in SPLIT:
        table, _, direct = price(z, s)
        main = errors(z, s, "curve", path, table)
        prior = errors(z, s, "race", old, table)
        # Use the full scope grid for the primary comparison.
        record(rows, s, "curve", "factor", main, prior, masks, stats)
        record(rows, s, "curve", "direct", main, dict(win=(direct - z["y"]) ** 2), masks, stats)
        record(rows, s, "curve", "linked", main, errors(z, s, "linked", wound, table), masks, stats)
        if s == "strict":
            for k in TEST:
                cmp = errors(z, s, k, path, table)
                if k == "zero":
                    for label in cmp:
                        np.testing.assert_array_equal(cmp[label], prior[label])
                    continue
                record(rows, s, "curve", k, main, cmp, masks, stats)
                if k == "long":
                    record(rows, s, k, "race_long", cmp, errors(z, s, k, old, table), masks, stats)
    df = pd.DataFrame(rows)
    df.loc[df.ref == "factor", "ref"] = "race"
    df.to_csv(OUT / "andraditescore.csv", index=False, float_format="%.10f")
    print(df.query("scope=='all' and task=='first8'").to_string(index=False))


if __name__ == "__main__":
    main()
