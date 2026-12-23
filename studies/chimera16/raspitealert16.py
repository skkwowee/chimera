"""Raspite. Compare replay warning precision and lead.
First eligible crossing per round. On a separate fixed review budget
use only the first decision in each round and rank by predicted risk
without observing outcomes. No live top-k policy is implied.
"""

import numpy as np
import pandas as pd
from adamitenet16 import k
from johannseniteaudit16 import slot
from johannsenitenet16 import forward
from raspitescore16 import FILE, LAW, arms, development, g, m, read, scopes
from seranditescore16 import e


def main():
    z, _, bank = read(FILE)
    d = development()[0]
    meta = d.iloc[z["r"]].reset_index(drop=True)
    live = z["live"]
    at = (100 * z["r"].astype(np.int64)[:, None] + np.arange(10)) * 10**7 + z["t"][:, None]
    lag = forward(k.events(), at, "take")
    first = scopes(z)["first"]
    rows = []
    with np.load(LAW) as f:
        for key in ("r", "t", "u"):
            np.testing.assert_array_equal(z[key], f[key])
        for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            for name, p in arms(z, split, f, bank).items():
                early, late = p.transpose(2, 0, 1)
                assert np.max(early + late) < 1.001
                for gate in (1.0, 0.15, 0.1):
                    score = np.where(live & (early <= gate), late, -1)
                    top = score.max(1)
                    who = score.argmax(1)
                    review = first[np.argsort(-top[first], kind="stable")]
                    for cut in (0.2, 0.25, 0.3, 200, 500):
                        j = e.first_crossing(z, top, cut) if cut < 1 else review[:cut]
                        if not len(j):
                            continue
                        assert (top[j] >= 0).all()
                        h = who[j]
                        t = lag[j, h]
                        good = (t > 16) & (t <= 64)
                        rows.append(
                            dict(
                                split=split,
                                design=name,
                                gate=gate,
                                cut=cut,
                                n=len(j),
                                eligible=len(first),
                                hits=good.sum(),
                                false=(~good).sum(),
                                early_hits=(t <= 16).sum(),
                                forecast=top[j].mean(),
                                observed=good.mean(),
                                early_mean=early[j, h].mean(),
                                median_s=np.median(t[good]) / 64 if good.any() else np.nan,
                            )
                        )
                        if split == "strict" and name == "full" and cut == 0.25 and gate == 0.15:
                            for a in list(j[good][:2]) + list(j[~good][:2]):
                                r = meta.iloc[a]
                                print(
                                    r["pair"],
                                    r["map"],
                                    r["round"],
                                    z["t"][a],
                                    slot(z["u"][a]),
                                    slot(who[a]),
                                    top[a],
                                    early[a, who[a]],
                                    lag[a, who[a]],
                                )
    pd.DataFrame(rows).to_csv(m.OUT / "raspitealert.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
