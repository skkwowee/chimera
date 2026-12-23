"""Evaluate physical aiming features and projection controls."""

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
    local,
    m,
    mixes,
    order,
    plans,
    read,
)
from crocoitepathaim16 import FILE as GEOMETRY
from crocoitepathnet16 import FILE as AUX
from crocoitepathready16 import FILE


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
    with np.load(REF) as ref, np.load(OLD) as old, np.load(AUX) as aux, np.load(GEOMETRY) as geo:
        for source in (ref, old, aux, geo):
            for key in ("r", "t", "u", "ix", "player", "helper", "rival"):
                np.testing.assert_array_equal(bank[key], source[key])
        for split, cv in g.clocks(d, dict(r=np.array([], int)), b["r"]):
            names = ["base", "ready", "wrong", "now", "static"]
            if split == "strict":
                names += ["eight", "horizontal", "reverse"]
            p = {name: bank[split + "_" + name] for name in names}
            p["prior"] = mixes(cv, ref, old, split, bins, gold)["mix"]
            p["shots"] = aux[split + "_shots"]
            p["taskmix"] = (p["shots"] + aux[split + "_direct"]) / 2
            p["geometry"] = geo[split + "_full"]
            p["blend"] = (p["geometry"] + p["ready"]) / 2
            err = losses(p, gold)
            for scope, (r, reduce) in units.items():
                for name, v in err.items():
                    if name == "ready":
                        continue
                    g.summarize(
                        rows,
                        d.iloc[r].reset_index(drop=True),
                        "damage",
                        split,
                        scope,
                        name + "_vs_ready",
                        ["joint"] + NAMES,
                        reduce(v),
                        reduce(err["ready"]),
                    )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitepathplane.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
