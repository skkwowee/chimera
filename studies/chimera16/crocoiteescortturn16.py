"""Post-feed update on surviving unresolved drops, including failures.
Instant denotes a release on the feed tick."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT, score, units
from crocoiteescortreact16 import FILE, development, sample


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as f:
        u, y, age, wait = [f[k] for k in ("u", "y", "age", "wait")]
        ids, r = np.unique(z["r"][u], return_inverse=True)
        tick = z["t"][u]
        plan = units(
            dict(r=ids),
            r,
            dict(all=y >= 0, instant=age == 0, old=age > 64, many=f["many"], fresh=(age == 0) & f["many"]),
        )
        cond = units(dict(r=ids), r, dict(picked=(y < 5) & f["many"], fresh=(y < 5) & (age == 0) & f["many"]))
        one = np.eye(6)[y]
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            pred = {k[len(key) :]: f[k] for k in f.files if k.startswith(key)}
            costs = {}
            who = {}
            for k, v in pred.items():
                costs[k] = np.c_[((v - one) ** 2).sum(1), (v[:, 5] - one[:, 5]) ** 2, v.argmax(1) != y]
                c = v[:, :5] / v[:, :5].sum(1, keepdims=True).clip(1.0e-10)
                who[k] = np.c_[((c - one[:, :5]) ** 2).sum(1), c.argmax(1) != y]
            score(rows, d, plan, split, "react", costs, ["six", "none", "error"], "both")
            score(rows, d, cond, split, "choice", who, ["who", "error"], "both")
            v = pred["both"]
            best = v[:, :5].max(1)
            slot = v[:, :5].argmax(1)
            for cut in (0.35, 0.5, 0.65):
                j = np.flatnonzero(best >= cut)
                j = j[np.lexsort((-best[j], tick[j], r[j]))]
                group = j[np.unique(r[j], return_index=True)[1]]
                hit = group[slot[group] == y[group]]
                miss = group[slot[group] != y[group]]
                rows.append(
                    dict(
                        panel="alert",
                        scope="all",
                        split=split,
                        design="both",
                        n=len(group),
                        cut=cut,
                        hits=len(hit),
                        forecast=best[group].mean(),
                        lead=np.median(wait[hit] - 32),
                        early=(wait[hit] >= 64).sum(),
                        possible=len(ids),
                        other=(y[miss] != 5).sum(),
                    )
                )
                if split == "strict" and cut == 0.5:
                    for sel in (hit, miss):
                        for j in sel[age[sel] == 0][:2]:
                            print(
                                d.iloc[ids[r[j]]][["demo", "round"]].tolist(),
                                tick[j] + 32,
                                slot[j],
                                best[j],
                                y[j],
                                wait[j] - 32,
                            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteescortturn.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
