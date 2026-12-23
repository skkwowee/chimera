"""Decompose ensemble gains and audit the first forecast per round.
Earliest qualifying tick, then highest probability. Lead for pairs
uses the second injury. Report first injury lead separately.
"""

import numpy as np
import pandas as pd
from crocoiteordercompare16 import (
    FILE,
    NAMES,
    OLD,
    combine,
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
from crocoitescore16 import e
from johannseniteaudit16 import slot


def mixes(cv, bank, old, split, bins, gold):
    p = old[split + "_full"]
    q = bank[split + "_sqrtbins"]
    s = bank[split + "_sqrt"]
    r = combine(p, bank[split + "_rowinner"])
    return dict(
        mix=(r + s) / 2,
        frequency=lift(cv, (p + q) / 2, bins, gold),
        uniform=(r + bank[split + "_row"]) / 2,
        single=s,
        single_inner=combine((p + q) / 2, bank[split + "_rowinner"]),
        prior=(lift(cv, p, bins, gold) + s) / 2,
        balance=(r + bank[split + "_round"]) / 2,
    )


def main():
    z, _, bank = read(FILE)
    b = local(z, bank)
    d = development()[0]
    units = plans(b, bank)
    bins, _, a, h = labels(z, bank)
    gold = np.eye(10)[order(a, h)]
    actual = endpoints(gold)
    rows = []
    with np.load(OLD) as old:
        for key in ("r", "t", "u", "ix", "player", "helper", "rival"):
            np.testing.assert_array_equal(bank[key], old[key])
        for split, cv in g.clocks(d, dict(r=np.array([], int)), b["r"]):
            pred = mixes(cv, bank, old, split, bins, gold)
            err = {k: np.c_[((p - gold) ** 2).sum(1), (endpoints(p) - actual) ** 2] for k, p in pred.items()}
            for scope, (r, reduce) in units.items():
                for name, v in err.items():
                    if name != "mix":
                        g.summarize(
                            rows,
                            d.iloc[r].reset_index(drop=True),
                            "order",
                            split,
                            scope,
                            name + "_vs_mix",
                            ["joint"] + NAMES,
                            reduce(v),
                            reduce(err["mix"]),
                        )
            for name in ("mix", "frequency"):
                for j in (3, 4, 5, 6, 7):
                    prob = endpoints(pred[name])[:, j]
                    for cut in (0.25, 0.5, 0.65, 0.75):
                        i = e.first_crossing(b, prob, cut)
                        if not len(i):
                            continue
                        hits = i[actual[i, j] > 0]
                        miss = i[actual[i, j] == 0]
                        first = np.minimum(a, h)
                        complete = first if j in (3, 4) else np.maximum(a, h)
                        rows.append(
                            dict(
                                panel="alert",
                                split=split,
                                scope="first",
                                design=name,
                                endpoint=NAMES[j],
                                cut=cut,
                                n=len(i),
                                eligible=len(np.unique(b["r"])),
                                hits=len(hits),
                                false=len(miss),
                                forecast=prob[i].mean(),
                                observed=actual[i, j].mean(),
                                first_s=np.median(first[hits]) / 64 if len(hits) else np.nan,
                                complete_s=np.median(complete[hits]) / 64 if len(hits) else np.nan,
                            )
                        )
                        if split == "strict" and name == "mix" and (j, cut) in [(4, 0.75), (5, 0.5)]:
                            for q in list(hits[:1]) + list(miss[:1]):
                                row = d.iloc[b["r"][q]]
                                print(
                                    NAMES[j],
                                    row.demo,
                                    row["round"],
                                    b["t"][q],
                                    slot(bank["player"][q]),
                                    slot(bank["helper"][q]),
                                    slot(bank["rival"][q]),
                                    prob[q],
                                    a[q],
                                    h[q],
                                )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiteorderalert.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
