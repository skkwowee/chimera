"""Ablate training-only tasks under matched sampling and output structure.
Compare independent repeated direct fits with task diversity.
"""

import numpy as np
import pandas as pd
from crocoiteorderalert16 import FILE as REF
from crocoiteorderalert16 import (
    NAMES,
    OLD,
    development,
    endpoints,
    g,
    labels,
    lift,
    local,
    m,
    mixes,
    order,
    plans,
    read,
)
from crocoitepathnet16 import FILE


def losses(pred, gold):
    return {name: np.c_[((p - gold) ** 2).sum(1), (endpoints(p) - endpoints(gold)) ** 2] for name, p in pred.items()}


def main():
    z, _, bank = read(FILE)
    b = local(z, bank)
    d = development()[0]
    units = plans(b, bank)
    bins, _, a, h = labels(z, bank)
    gold = np.eye(10)[order(a, h)]
    rows = []
    with np.load(REF) as ref, np.load(OLD) as old:
        for source in (ref, old):
            for key in ("r", "t", "u", "ix", "player", "helper", "rival"):
                np.testing.assert_array_equal(bank[key], source[key])
        for split, cv in g.clocks(d, dict(r=np.array([], int)), b["r"]):
            p = {
                name: bank[split + "_" + name]
                for name in ["shots", "direct", "repeat", "survival", "late", "wrong", "motion", "weapon_swap"]
            }
            np.testing.assert_array_equal(p["shots"], ref[split + "_sqrt"])
            if split == "strict":
                p["self"] = bank[split + "_self"]
                p["simple"] = lift(cv, bank[split + "_simplebins"], bins, gold)
            p["repeatmix"] = (p["direct"] + p["repeat"]) / 2
            p["taskmix"] = (p["direct"] + p["shots"]) / 2
            p["prior"] = mixes(cv, ref, old, split, bins, gold)["mix"]
            err = losses(p, gold)
            for scope, (r, reduce) in units.items():
                for name, v in err.items():
                    if name == "shots":
                        continue
                    g.summarize(
                        rows,
                        d.iloc[r].reset_index(drop=True),
                        "damage",
                        split,
                        scope,
                        name + "_vs_shots",
                        ["joint"] + NAMES,
                        reduce(v),
                        reduce(err["shots"]),
                    )
                g.summarize(
                    rows,
                    d.iloc[r].reset_index(drop=True),
                    "damage",
                    split,
                    scope,
                    "repeatmix_vs_taskmix",
                    ["joint"] + NAMES,
                    reduce(err["repeatmix"]),
                    reduce(err["taskmix"]),
                )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitepathscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
