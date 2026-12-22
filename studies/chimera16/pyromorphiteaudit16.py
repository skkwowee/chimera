"""Pyromorphite. First replay alerts for a carrier or access loss.
Hold the C4 carrier fixed at the miss. A death within two seconds
counts even if they pass the C4 or plant before dying. Separate
carrier-first trades from the broader carrier mortality event.
"""

import numpy as np
import pandas as pd
from johannseniteaudit16 import slot
from pyromorphitebomb16 import inventory
from pyromorphitescore16 import FILE, SETS, development, distributions, g, load, m, objective, read, targets
from seranditescore16 import e


def main():
    z, _, bank = read(FILE)
    d = development()[0]
    w = load(z)
    c4, _ = inventory(z, w)
    held = c4.any(1)
    car = c4.argmax(1)
    meta = d.iloc[z["r"]].reset_index(drop=True)
    first, reply, trade, helper, lead, end, dead = targets(z)
    victim = (first - 1) // 5
    a = objective(z, w)[0][:, :5, 0]
    nearest = a.argmax(1)
    row = np.arange(len(a))
    t_win = z["win"] == (z["u"] < 5)
    rows = []
    for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        risks = {name: v[:, 0] @ SETS for name, v in distributions(bank[split], z["live"]).items()}
        for role, who, mask in [
            ("holder", car, held),
            ("other", car, held & (car != z["u"])),
            ("first", car, held & (car == z["u"])),
            ("front", nearest, a.max(1) > 0),
        ]:
            ix = np.flatnonzero(mask)
            y = dead[row, who]
            lag = z["die"][row, who]
            pred = {k: np.where(mask, p[row, who], -1.0) for k, p in risks.items()}
            for k in ("flat", "wrong"):
                g.summarize(
                    rows,
                    meta.iloc[ix],
                    "brier",
                    split,
                    role,
                    k + "_vs_named",
                    ["death"],
                    ((pred[k][ix] - y[ix]) ** 2)[:, None],
                    ((pred["named"][ix] - y[ix]) ** 2)[:, None],
                )
            p = pred["named"]
            for cut in (0, 0.25, 0.4, 0.5, 0.6, 0.75):
                i = e.first_crossing(z, p, cut)
                if not len(i):
                    continue
                good = i[y[i]]
                opener = good[victim[good] == who[good]]
                answered = opener[trade[opener]]
                rows.append(
                    dict(
                        panel="calls",
                        split=split,
                        scope=role,
                        design="named",
                        cut=cut,
                        eligible=len(np.unique(z["r"][ix])),
                        n=len(i),
                        hits=len(good),
                        false=len(i) - len(good),
                        predicted=p[i].mean(),
                        observed=y[i].mean(),
                        opener=len(opener),
                        answered=len(answered),
                        wins=t_win[i].sum(),
                        median_s=np.median(lag[good]) / 64 if len(good) else np.nan,
                        early=(lag[good] >= 32).sum(),
                    )
                )
                if role == "holder" and cut == 0.5 and split == "strict":
                    for j in list(answered[:2]) + list(good[lag[good] >= 32][:2]) + list(i[~y[i]][:2]):
                        s = meta.iloc[j]
                        print(
                            s["pair"],
                            s["map"],
                            s["round"],
                            z["t"][j],
                            slot(z["u"][j]),
                            slot(who[j]),
                            p[j],
                            lag[j],
                            victim[j],
                            trade[j],
                            end[j],
                            slot(helper[j]),
                            t_win[j],
                        )
    pd.DataFrame(rows).to_csv(m.OUT / "pyromorphiteaudit.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
