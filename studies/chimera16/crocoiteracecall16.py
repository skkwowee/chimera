"""Can an early warning avoid already decided cleanups?
First threshold per round. Count early and competing outcomes against late calls.
"""

import numpy as np
import pandas as pd
from crocoiteraceearly16 import FILE, cohort, development, labels, sample, setup
from crocoiteracescore16 import curves, e, m, score


def main():
    d = development()[0]
    z = sample()
    b, units, _, lag = setup(z)
    t = labels(d, z, b, lag)
    end = z["remaining"][cohort(z)] - 16
    win = d.win.to_numpy()[b["r"]]
    rows = []
    with np.load(FILE) as f:
        for split in ("strict", "teams", "maps"):
            bank = curves(f, b, split)
            for j, name in ((0, "plant"), (1, "ct"), (2, "t")):
                good = (t == 3 + j) | (t == 6 + j) | (t == 9 + j)
                lead = np.minimum(end, lag) / 64
                for k in ("base", "full", "carrier", "wrong", "distance"):
                    p = bank[k][:, [3 + j, 6 + j, 9 + j]].sum(1)
                    for cut in (0.15, 0.25, 0.4, 0.5, 0.65):
                        sel = e.first_crossing(b, p, cut)
                        if not len(sel):
                            continue
                        hit = sel[good[sel]]
                        miss = sel[~good[sel]]
                        rows.append(
                            dict(
                                panel="late",
                                split=split,
                                scope="first",
                                design=k,
                                endpoint=name,
                                cut=cut,
                                n=len(sel),
                                eligible=len(units["round"][0]),
                                forecast=p[sel].mean(),
                                hits=len(hit),
                                observed=good[sel].mean(),
                                early=(t[sel] == j).sum(),
                                open=(t[sel] == 12).sum(),
                                median=np.median(lead[hit]) if len(hit) else np.nan,
                                t_wins=win[sel].sum(),
                            )
                        )
                        if split == "strict" and k == "full" and cut == 0.4:
                            for q in np.r_[hit[:2], miss[:2]]:
                                info = d.iloc[b["r"][q]]
                                print(name, info.demo, info["round"], b["t"][q] + 16, p[q], t[q], lead[q], win[q])
                loss = {
                    k: ((v[:, [3 + j, 6 + j, 9 + j]].sum(1) - good) ** 2)[:, None]
                    for k, v in bank.items()
                    if k != "flat"
                }
                score(rows, d, units, split, "late_" + name, loss, [name], "full")
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiteracecall.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
