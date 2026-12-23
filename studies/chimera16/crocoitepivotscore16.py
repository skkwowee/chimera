"""Use one vote per opening with eligible players. Report exact-clock controls."""

import numpy as np
import pandas as pd
from crocoitefocusbase16 import curves, m, scopes
from crocoitemapcarrier16 import fit
from crocoitepivotnet16 import FILE, data, development, g, sample
from crocoiteracescore16 import score


def units(b, r, masks):
    out = {}
    for name, mask in masks.items():
        n = np.bincount(r[mask], minlength=len(b["r"]))
        if not n.any():
            continue

        def reduce(v, n=n, mask=mask):
            return np.column_stack(
                [np.bincount(r[mask], weights=w, minlength=len(n))[n > 0] / n[n > 0] for w in v[mask].T]
            )

        out[name] = (b["r"][n > 0], reduce)
    return out


def main():
    d = development()[0]
    z = sample()
    b, allowed, hit, make = data(z)
    r, i = np.where(allowed)
    y = hit(128)[r, i].astype(float)
    x = make("simple")[r, i]
    ally = x[:, 1] > 0
    ct = i >= 5
    first = scopes(d, b)
    masks = dict(
        all=ct | ~ct,
        ct=ct,
        t=~ct,
        ally=ally,
        enemy=~ally,
        ct_away=ct & (x[:, 19] < 0),
        ct_damage=ct & np.isin(b["r"][r], first["damage"][0]),
        gun=np.isin(b["r"][r], first["gun"][0]),
    )
    group = units(b, r, masks)
    rows = []
    with np.load(FILE) as f:
        for split, cv in g.clocks(d, dict(r=np.array([], int)), b["r"]):
            bank = curves(f, b, split)
            folds = cv[0][:, r], cv[1][:, r]
            for k, v in dict(
                linear=x, prior=x[:, :19], velocity=x[:, [0, 7, 8, 19, 20, 21]], cues=make("full")[r, i]
            ).items():
                bank[k] = fit(v, y, folds)
            pred = {k: ((v - y) ** 2)[:, None] for k, v in bank.items()}
            for ref in ("full", "simple"):
                score(rows, d, group, split, "reverse_" + ref, pred, ["brier"], ref)
            for side, mask in (("ct", ct), ("t", ~ct)):
                for k in ("full", "simple", "linear", "velocity", "prior"):
                    p = bank[k]
                    sel = np.lexsort((i, -p, r))
                    sel = sel[mask[sel]]
                    sel = sel[np.unique(r[sel], return_index=True)[1]]
                    for cut in (0.2, 0.3, 0.4, 0.5, 0.6):
                        a = sel[p[sel] >= cut]
                        if not len(a):
                            continue
                        rows.append(
                            dict(
                                panel="pick",
                                scope=side,
                                split=split,
                                design=k,
                                n=len(a),
                                cut=cut,
                                hits=y[a].sum(),
                                forecast=p[a].mean(),
                                observed=y[a].mean(),
                                early=(hit(80)[r[a], i[a]] * y[a]).sum(),
                                held=(hit(192)[r[a], i[a]] * y[a]).sum(),
                            )
                        )
                        if k == "simple" and split == "strict" and side == "ct" and cut == 0.4:
                            for label in (1, 0):
                                for j in a[y[a] == label][:2]:
                                    info = d.iloc[b["r"][r[j]]]
                                    print(
                                        info.demo, info["round"], b["t"][r[j]] + 16, i[j], p[j], x[j, 7], x[j, 19], y[j]
                                    )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitepivotscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
