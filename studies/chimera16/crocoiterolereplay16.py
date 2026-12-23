"""Where the tactical forecast moves estimated win probability.
First absolute crossing per round. Orient probabilities toward the
side receiving an increase, even when it remains the underdog.
The contrast is between forecasts on the same report, not a
before-after change, treatment effect, or player recommendation.
"""

import numpy as np
import pandas as pd
from crocoitebranchcompare16 import e, slot
from crocoitebranchduel16 import BITS, MARGIN
from crocoitebranchscore16 import designs, g, load, m, price
from crocoiteroleref16 import FILE


def main():
    d, z, code = load()
    y = d.win.to_numpy()[z["r"]].astype(float)
    x = designs(d, z)["surviving"]
    table = np.eye(11)[MARGIN.astype(int) + 5]
    rows = []
    with np.load(FILE) as f:
        for k in ("r", "t", "i", "j"):
            np.testing.assert_array_equal(z[k], f[k])
        for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            cost, direct = price(x, y, MARGIN[code], cv)
            law = f[split + "_lean"]
            p = law @ table
            joint = (p * cost).sum(1)
            blend = (direct + joint) / 2
            increase = blend - direct
            for cut in (0.0, 0.02, 0.04, 0.06):
                sel = e.first_crossing(z, abs(increase), cut)
                if not len(sel):
                    continue
                t = increase[sel] >= 0

                def side(v, sel=sel, t=t):
                    return np.where(t, v[sel], 1 - v[sel])

                a, b, w = side(direct), side(blend), side(y)
                g.summarize(
                    rows,
                    d.iloc[z["r"][sel]].reset_index(drop=True),
                    "move",
                    split,
                    "first",
                    str(cut),
                    ["win"],
                    ((a - w) ** 2)[:, None],
                    ((b - w) ** 2)[:, None],
                )
                rows[-1].update(
                    eligible=len(np.unique(z["r"])),
                    direct=a.mean(),
                    forecast=b.mean(),
                    observed=w.mean(),
                    hits=w.sum(),
                    changed=((a < 0.5) & (b >= 0.5)).sum(),
                )
                if split == "strict" and cut == 0.04:
                    for outcome in (1, 0):
                        ids = sel[w == outcome]
                        if not len(ids):
                            continue
                        j = ids[np.argmax(abs(increase[ids]))]
                        h = d.iloc[z["r"][j]]
                        risk = law[j] @ BITS
                        print(
                            h.demo,
                            h["round"],
                            z["t"][j],
                            slot(z["i"][j]),
                            slot(z["j"][j]),
                            direct[j],
                            blend[j],
                            y[j],
                            risk.round(2),
                            BITS[code[j]],
                        )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiterolereplay.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
