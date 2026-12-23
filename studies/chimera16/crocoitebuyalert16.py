"""Site pressure coupled to the clock. Score first alerts for
the attacking side. Use strict within-round aggregation on even
equipment and manpower as a check against economy confounding.
"""

import numpy as np
import pandas as pd
from crocoiteaidscore16 import data, g, groups, m, plans, price, truth
from crocoitebuylinear16 import models
from crocoitebuynet16 import FILE
from crocoitebuysite16 import keys, target
from crocoitebuystrata16 import slices
from crocoitescore16 import e
from johannseniteaudit16 import slot


def main():
    d, z, f = data(FILE)
    x = models(d, z)
    win = d.win.to_numpy()[z["r"]].astype(float)
    lag = target(z)
    plant = (lag <= 768).astype(float)
    with np.load(m.OUT / "refugegrid-local.npz") as grid:
        key = keys(grid["r"], grid["tick"], grid["i"], grid["j"])
        order = np.argsort(key)
        want = keys(z["r"], z["tick"], z["i"], z["j"])
        q = order[np.searchsorted(key[order], want)]
        np.testing.assert_array_equal(key[q], want)
        left = (grid["remaining"][q] - 32) / 64
    delta = truth(z)[1]
    units = groups(z)
    for k, h in slices(d, z).items():
        if k in ("balanced", "all_armored", "missing_uneven", "equal"):
            units[k] = plans(z, h)["round"]
    t = (z["t"] - z["start"]) / 64
    for name, h in (("early", t < 45), ("late", t >= 75), ("middle", (t >= 45) & (t < 75))):
        units[name] = plans(z, h)["round"]
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        values = {}
        p = f[split + "_combined"][:, 10:21]
        for k in ("base", "route", "clock"):
            cost, direct = price(x[k], win, delta, cv)
            values[k] = (p * cost).sum(1)
            if k == "clock":
                values["direct"] = direct
                values["nofocus"] = (cost * f[split + "_base"][:, 10:21]).sum(1)
        prob = np.zeros(len(x["route"]))
        for tr, te in zip(*cv, strict=True):
            train, st = m.transform(x["route"], tr)
            prob[te] = m.expit(st(x["route"][te]) @ m.logistic(train, plant[tr], penalty=120))
        for scope, (r, reduce) in units.items():
            err = {k: reduce(((v - win) ** 2)[:, None]) for k, v in values.items()}
            for k, v in err.items():
                if k != "clock":
                    g.summarize(
                        rows,
                        d.iloc[r].reset_index(drop=True),
                        "price",
                        split,
                        scope,
                        k + "_vs_clock",
                        ["win"],
                        v,
                        err["clock"],
                    )
        for k, p, y, lead in (
            ("plant", prob, plant, lag / 64),
            ("clock", values["clock"], win, left),
            ("base", values["base"], win, left),
        ):
            for cut in (0.5, 0.7, 0.8, 0.9):
                ids = e.first_crossing(z, p, cut)
                hit = ids[y[ids] > 0]
                if not len(hit):
                    continue
                rows.append(
                    dict(
                        panel="first",
                        split=split,
                        scope="round",
                        design=k,
                        endpoint="plant" if k == "plant" else "win",
                        cut=cut,
                        n=len(ids),
                        eligible=len(np.unique(z["r"])),
                        hits=len(hit),
                        forecast=p[ids].mean(),
                        observed=len(hit) / len(ids),
                        median_s=np.median(lead[hit]),
                    )
                )
                if split == "strict" and ((k == "plant" and cut == 0.5) or (k == "clock" and cut == 0.8)):
                    for mask in (y[ids] > 0, y[ids] == 0):
                        if not mask.any():
                            continue
                        i = ids[mask][(values["clock"] - values["base"])[ids[mask]].argmax()]
                        r = d.iloc[z["r"][i]]
                        print(
                            k,
                            r.demo,
                            r["round"],
                            z["t"][i],
                            slot(z["i"][i]),
                            slot(z["j"][i]),
                            values["base"][i],
                            values["clock"][i],
                            prob[i],
                            lag[i] / 64,
                            win[i],
                            left[i],
                        )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitebuyalert.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
