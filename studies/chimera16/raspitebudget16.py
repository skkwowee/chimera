"""Raspite. Compare replay retrieval at identical review budgets.
For each model consider only each round's first decision and its
highest scoring eligible slot. Rank the rounds before viewing future
events. Score hits per eligible round, zero where not selected.
Intervals resample series at fixed predictions and fixed selections.
"""

import numpy as np
import pandas as pd
from raspitescore16 import FILE, LAW, arms, development, g, m, read, scopes, truth


def main():
    z, _, bank = read(FILE)
    d = development()[0]
    first = scopes(z)["first"]
    a = truth(z)[first]
    y = a[:, :, 0] - a[:, :, 4]
    meta = d.iloc[z["r"][first]].reset_index(drop=True)
    rows = []
    with np.load(LAW) as f:
        for k in ("r", "t", "u"):
            np.testing.assert_array_equal(f[k], z[k])
        for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            pred = arms(z, split, f, bank)
            for budget in (200, 500):
                hits = {}
                for name in ("direct", "full", "base", "peer", "noevents", "ungated"):
                    p = pred["full" if name == "ungated" else name][first]
                    gate = 1 if name == "ungated" else 0.15
                    score = np.where(z["live"][first] & (p[:, :, 0] <= gate), p[:, :, 1], -1)
                    top = score.max(1)
                    j = np.argsort(-top, kind="stable")[:budget]
                    assert (top[j] >= 0).all()
                    h = score.argmax(1)[j]
                    out = np.zeros(len(first))
                    out[j] = y[j, h]
                    hits[name] = out
                print(split, budget, {k: v.sum() for k, v in hits.items()})
                for key in hits:
                    if key == "full":
                        continue
                    g.summarize(
                        rows,
                        meta,
                        "missed_fraction",
                        split,
                        "first",
                        key + "_vs_full",
                        [str(budget)],
                        (1 - hits[key])[:, None],
                        (1 - hits["full"])[:, None],
                    )
                    rows[-1].update(left_hits=int(hits[key].sum()), right_hits=int(hits["full"].sum()))
    pd.DataFrame(rows).to_csv(m.OUT / "raspitebudget.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
