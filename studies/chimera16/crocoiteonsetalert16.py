"""Compare the reported injury to an immediate update for every
surviving player's exposure. Compare first alerts for the injured
side, selecting the highest probability on simultaneous crossings.
Examples select the largest absolute revision among hits or misses.
"""

import numpy as np
import pandas as pd
from crocoiteonsetcover16 import at, data, designs, g, m, plans
from crocoitescore16 import e
from johannseniteaudit16 import slot


def main():
    d, z, _ = data()
    x = designs(d, z)
    win = d.win.to_numpy()[z["r"]].astype(float)
    hp = at(z, -1)[np.arange(len(win)), z["j"], 5]
    units = plans(z, z["live"].any(1))
    for k, h in dict(fatal=z["dmg"] >= hp, live=z["dmg"] < hp, shared=x["support"][:, -2] != 0).items():
        units[k] = plans(z, h)["round"]
    rows = []
    side = z["j"] < 5
    label = np.where(side, win, 1 - win)
    for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        p = {}
        for k in ("report", "wide", "surviving"):
            v = x[k]
            h = np.zeros(len(v))
            for tr, te in zip(*cv, strict=True):
                train, st = m.transform(v, tr)
                h[te] = m.expit(st(v[te]) @ m.logistic(train, win[tr], penalty=120))
            p[k] = np.where(side, h, 1 - h)
            for cut in (0.6, 0.7, 0.8):
                sel = e.first_crossing(z, p[k], cut)
                if not len(sel):
                    continue
                hit = label[sel] > 0
                rows.append(
                    dict(
                        panel="alert",
                        split=split,
                        scope="first",
                        design=k,
                        endpoint="win",
                        n=len(sel),
                        eligible=len(np.unique(z["r"])),
                        hits=hit.sum(),
                        observed=hit.mean(),
                        forecast=p[k][sel].mean(),
                        cut=cut,
                        median_s=np.median(z["remaining"][sel[hit]]) / 64,
                    )
                )
                if split == "strict" and k == "surviving" and cut == 0.7:
                    for good in (True, False):
                        ids = sel[hit == good]
                        q = ids[np.abs(p[k][ids] - p["report"][ids]).argmax()]
                        rr = d.iloc[z["r"][q]]
                        print(
                            rr.demo,
                            rr["round"],
                            z["t"][q],
                            slot(z["i"][q]),
                            slot(z["j"][q]),
                            p["report"][q],
                            p[k][q],
                            label[q],
                            z["remaining"][q] / 64,
                        )
        for scope, (r, reduce) in units.items():
            err = {k: reduce(((v - label) ** 2)[:, None]) for k, v in p.items()}
            for k, v in err.items():
                if k != "surviving":
                    g.summarize(
                        rows,
                        d.iloc[r].reset_index(drop=True),
                        "price",
                        split,
                        scope,
                        k + "_vs_surviving",
                        ["win"],
                        v,
                        err["surviving"],
                    )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiteonsetalert.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
