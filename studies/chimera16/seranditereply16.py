"""Serandite. Estimate actual trades from two-sided deaths.
Fit the conditional chance of a reply among realized exchanges in
training only. Integrate with held two-sided death forecasts. Track
the consequences of fitting a conditional rate against a mismatched
first stage. Labels permit all death weapons as in seranditeaudit.
"""

import numpy as np
import pandas as pd
from seranditeactual16 import FILE as FIELD
from seranditeaudit16 import replies
from seranditescore16 import FILE, development, e, g, m, outcomes, read, scopes, sequence


def main():
    z, _, arms = read(FILE)
    with np.load(FIELD) as f:
        for k in ("r", "t", "u"):
            np.testing.assert_array_equal(f[k], z[k])
        field = dict(f)
    d = development()[0]
    meta = d.iloc[z["r"]].reset_index(drop=True)
    first, dead = outcomes(z, 128)
    trade = replies(z, first)[-1].astype(float)
    both = dead[:, :5].any(1) & dead[:, 5:].any(1)
    ally = np.arange(10) // 5 == z["u"][:, None] // 5
    core = np.c_[z["core"], z["margin"], (z["live"] & ally).sum(1), (z["live"] & ~ally).sum(1)]
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        p = sequence(arms[split + "_128"], ally)[2]
        direct = np.zeros(len(p))
        const = direct.copy()
        gate = direct.copy()
        local = direct.copy()
        for tr, te in zip(*cv, strict=True):
            x, st = m.transform(core, tr)
            test = st(core[te])
            direct[te] = m.expit(test @ m.logistic(x, trade[tr], penalty=120))
            gate[te] = m.expit(test @ m.logistic(x, both[tr].astype(float), penalty=120))
            const[te] = trade[tr & both].mean()
            local[te] = m.expit(test @ m.logistic(x[both[tr]], trade[tr & both], penalty=120))
        scores = dict(
            field=field[split + "_0"],
            aux=field[split + "_1"],
            direct=direct,
            context=gate * local,
            constant=p * const,
            staged=p * local,
        )
        for scope, i in scopes(z).items():
            for k, v in scores.items():
                if k == "staged":
                    continue
                g.summarize(
                    rows,
                    meta.iloc[i],
                    "brier",
                    split,
                    scope,
                    k + "_vs_staged",
                    ["trade"],
                    ((v - trade) ** 2)[i, None],
                    ((scores["staged"] - trade) ** 2)[i, None],
                )
        for k, v in scores.items():
            for cut in (0.1, 0.2, 0.3):
                i = e.first_crossing(z, v, cut)
                if not len(i):
                    continue
                rows.append(
                    dict(
                        panel="calls",
                        split=split,
                        scope="round",
                        design=k,
                        endpoint="trade",
                        n=len(i),
                        cut=cut,
                        hits=trade[i].sum(),
                        observed=trade[i].mean(),
                        forecast=v[i].mean(),
                    )
                )
        print(split, trade.mean(), {k: ((v - trade) ** 2).mean() for k, v in scores.items()})
    pd.DataFrame(rows).to_csv(m.OUT / "seranditereply.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
