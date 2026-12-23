"""Does cue history buy earlier warning after the original line closes?
First crossing by round on fresh breaks. Late means the FIRST alternate
hit falls at ticks 17 to 128. An earlier hit is a negative for late.
Assess compact regularized geometry and cue extensions at fixed scales.
"""

import numpy as np
import pandas as pd
from crocoitearcpursuit16 import features, g, m, prepare


def main():
    d, r, tick, models, y, link, other, _, _, i, j, lag, fresh, _, _, _ = prepare()
    x = features(r, tick, i, j, models)
    mask = fresh & ~link
    labels = np.c_[y[:, 1], (lag > 16) & (lag <= 128), y[:, 2:]]
    ids, inv = np.unique(r[mask], return_inverse=True)
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), r):
        loss = {}
        for name, weight in [
            ("base", 1.0),
            ("geo", 1.0),
            ("closing", 1.0),
            ("reports", 1.0),
            ("reports", 0.2),
            ("reports", 0.05),
        ]:
            p = np.zeros_like(labels)
            v = x[name]
            for tr, te in zip(*cv, strict=True):
                base, st = m.transform(v, tr)
                test = st(v[te])
                col = x["base"].shape[1] + 1
                base[:, col:] *= weight
                test[:, col:] *= weight
                coef = np.stack([m.logistic(base, t, penalty=60) for t in labels[tr].T], 1)
                p[te] = m.expit(test @ coef)
            tag = name if weight == 1 else name + str(weight)
            out = np.zeros((len(ids), 4))
            np.add.at(out, inv, ((p - labels) ** 2)[mask])
            loss[tag] = out / np.bincount(inv)[:, None]
            if tag != "base":
                g.summarize(
                    rows,
                    d.iloc[ids].reset_index(drop=True),
                    "brier",
                    split,
                    "closed",
                    "base_vs_" + tag,
                    ["alternate", "late", "death", "win"],
                    loss["base"],
                    loss[tag],
                )
            for task, jj in [("alternate", 0), ("late", 1)]:
                for cut in (0.15, 0.20, 0.25, 0.35, 0.5):
                    pred = p[:, jj]
                    a = np.flatnonzero(mask & (pred >= cut))
                    a = a[np.lexsort((-pred[a], tick[a], r[a]))]
                    a = a[np.unique(r[a], return_index=True)[1]]
                    if not len(a):
                        continue
                    hit = a[labels[a, jj] > 0]
                    rows.append(
                        dict(
                            panel="alert",
                            split=split,
                            scope="closed",
                            design=tag,
                            endpoint=task,
                            cut=cut,
                            n=len(a),
                            eligible=len(ids),
                            hits=len(hit),
                            early=(lag[a] <= 16).sum(),
                            forecast=pred[a].mean(),
                            observed=labels[a, jj].mean(),
                            median_s=np.median(lag[hit]) / 64 if len(hit) else np.nan,
                        )
                    )
                    if task == "late" and cut == 0.2 and split == "strict" and tag == "reports":
                        for q in list(hit[:2]) + list(a[labels[a, jj] == 0][:2]):
                            print(
                                d.iloc[r[q]].demo,
                                d.iloc[r[q]]["round"],
                                tick[q] + 32,
                                g.slot(i[q]),
                                g.slot(j[q]),
                                pred[q],
                                lag[q],
                                bool(other[q]),
                            )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitearcalert.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
